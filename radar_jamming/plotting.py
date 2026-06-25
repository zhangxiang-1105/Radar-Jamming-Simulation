"""Chinese-labelled diagnostic and range-Doppler plots."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Keep Matplotlib's cache writable even when the user's home directory is read-only.
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "radar_jamming_matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from scipy import signal

from .config import PlotConfig, RadarConfig, TargetConfig
from .signals import transmit_pulse
from .simulation import SimulationResult


SCENARIO_TITLES = {
    "baseline": "无干扰基线",
    "am_noise": "噪声调幅干扰",
    "fm_noise": "噪声调频干扰",
    "comb_spectrum": "梳状谱干扰",
    "frequency_shift": "移频干扰",
    "isrj": "间歇采样转发干扰",
    "cosine_phase": "余弦调相干扰",
}


def configure_chinese_font() -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.max_open_warning"] = 30


def _to_db(values: np.ndarray, reference: float) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(values), np.finfo(float).tiny) / reference)


def _range_doppler_chart_data(
    result: SimulationResult,
    plot_config: PlotConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    processed = result.processing
    range_mask = (processed.range_axis_m >= plot_config.range_min_m) & (
        processed.range_axis_m <= plot_config.range_max_m
    )
    if not np.any(range_mask):
        raise ValueError("The configured plot range does not contain any range bins")
    range_km = processed.range_axis_m[range_mask] / 1e3
    velocity_m_s = processed.velocity_axis_m_s
    rd_db = _to_db(processed.range_doppler[:, range_mask], result.reference_peak)
    rd_db = np.clip(rd_db, plot_config.db_min, plot_config.db_max)
    return range_km, velocity_m_s, rd_db


def _add_standalone_header(
    figure: plt.Figure,
    title: str,
    subtitle: str,
    *,
    left: float,
) -> None:
    figure.text(left, 0.97, title, ha="left", va="top", fontsize=16, fontweight="bold", color="#1F2430")
    figure.text(left, 0.92, subtitle, ha="left", va="top", fontsize=10, color="#6F768A")


def _peak_preserving_range_downsample(
    range_km: np.ndarray,
    rd_db: np.ndarray,
    max_range_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce 3D polygon count while retaining the strongest value in each range group."""
    if range_km.size <= max_range_bins:
        return range_km, rd_db
    edges = np.linspace(0, range_km.size, max_range_bins + 1, dtype=int)
    centres = np.empty(max_range_bins, dtype=float)
    reduced = np.empty((rd_db.shape[0], max_range_bins), dtype=float)
    for index, (start, stop) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        stop = max(stop, start + 1)
        centres[index] = float(np.mean(range_km[start:stop]))
        reduced[:, index] = np.max(rd_db[:, start:stop], axis=1)
    return centres, reduced


def _isrj_active_slice(signal_data: np.ndarray, radar: RadarConfig) -> slice:
    envelope = np.abs(signal_data)
    threshold = max(float(np.max(envelope)) * 1e-6, np.finfo(float).tiny)
    active = np.flatnonzero(envelope > threshold)
    if active.size == 0:
        return slice(0, radar.samples_per_pri)
    margin = int(round(1.0e-6 * radar.sampling_rate_hz))
    start = max(0, int(active[0]) - margin)
    stop = min(radar.samples_per_pri, int(active[-1]) + margin + 1)
    return slice(start, stop)


def _isrj_local_range_mask(
    range_axis_m: np.ndarray,
    centre_range_m: float,
    plot_config: PlotConfig,
) -> np.ndarray:
    half_width_m = max(plot_config.rd_zoom_range_half_width_m, 900.0)
    return np.abs(range_axis_m - centre_range_m) <= half_width_m


def _local_false_target_peaks(
    ranges_m: np.ndarray,
    amplitudes: np.ndarray,
    radar: RadarConfig,
) -> np.ndarray:
    if ranges_m.size < 3 or not np.any(amplitudes):
        return np.empty(0, dtype=int)
    range_bin_m = float(np.mean(np.diff(ranges_m)))
    peak_distance = max(1, int(round(2.0 * radar.range_resolution_m / range_bin_m)))
    peaks, properties = signal.find_peaks(
        amplitudes,
        distance=peak_distance,
        prominence=0.08 * float(np.max(amplitudes)),
    )
    if peaks.size <= 12:
        return peaks
    strongest = np.argsort(properties["prominences"])[-12:]
    return np.sort(peaks[strongest])


def _plot_isrj_time_domain(
    axis: plt.Axes,
    diagnostic: np.ndarray,
    radar: RadarConfig,
) -> None:
    window = _isrj_active_slice(diagnostic, radar)
    time_us = np.arange(radar.samples_per_pri)[window] / radar.sampling_rate_hz * 1e6
    envelope = np.abs(diagnostic[window])
    reference = max(float(np.max(envelope)), np.finfo(float).tiny)
    axis.step(time_us, envelope / reference, where="post", linewidth=1.4, label="采样门控包络")
    axis.plot(time_us, np.real(diagnostic[window]) / reference, linewidth=0.65, alpha=0.75, label="实部")
    axis.set(
        xlabel="快时间（μs）",
        ylabel="归一化幅度",
        title="ISRJ时域局部：周期采样门控",
    )
    axis.set_ylim(-1.15, 1.2)
    axis.legend(loc="upper right")
    axis.grid(alpha=0.25)


def _plot_isrj_range_profile(
    axis: plt.Axes,
    result: SimulationResult,
    radar: RadarConfig,
    target: TargetConfig,
    plot_config: PlotConfig,
) -> None:
    processed = result.processing
    velocity_index = int(
        np.argmin(np.abs(processed.velocity_axis_m_s - result.metrics.global_peak_velocity_m_s))
    )
    range_mask = _isrj_local_range_mask(
        processed.range_axis_m,
        result.metrics.global_peak_range_m,
        plot_config,
    )
    ranges_m = processed.range_axis_m[range_mask]
    amplitudes = np.abs(processed.range_doppler[velocity_index, range_mask])
    reference = max(float(np.max(amplitudes)), np.finfo(float).tiny)
    profile_db = _to_db(amplitudes, reference)
    axis.plot(ranges_m / 1e3, profile_db, linewidth=0.9, label="局部脉压距离像")
    peak_indices = _local_false_target_peaks(ranges_m, amplitudes, radar)
    if peak_indices.size:
        axis.plot(
            ranges_m[peak_indices] / 1e3,
            profile_db[peak_indices],
            linestyle="none",
            marker="o",
            markersize=4.2,
            markerfacecolor="white",
            markeredgecolor="tab:blue",
            label="距离假目标峰",
        )
    if ranges_m[0] <= target.range_m <= ranges_m[-1]:
        axis.axvline(target.range_m / 1e3, color="tab:red", linestyle="--", label="真实目标")
    axis.set(
        xlabel="距离（km）",
        ylabel="局部归一化幅度（dB）",
        title="ISRJ局部脉冲压缩峰列",
    )
    axis.set_ylim(-45, 3)
    axis.legend(loc="upper right")
    axis.grid(alpha=0.25)


def _plot_isrj_range_doppler(
    axis: plt.Axes,
    result: SimulationResult,
    radar: RadarConfig,
    plot_config: PlotConfig,
) -> plt.AxesImage:
    processed = result.processing
    range_mask = _isrj_local_range_mask(
        processed.range_axis_m,
        result.metrics.global_peak_range_m,
        plot_config,
    )
    velocity_mask = (
        np.abs(processed.velocity_axis_m_s - result.metrics.global_peak_velocity_m_s)
        <= plot_config.rd_zoom_velocity_half_width_m_s
    )
    if not np.any(range_mask) or not np.any(velocity_mask):
        raise ValueError("The configured ISRJ zoom window does not contain any range-Doppler bins")
    local_rd = processed.range_doppler[np.ix_(velocity_mask, range_mask)]
    reference = max(float(np.max(np.abs(local_rd))), np.finfo(float).tiny)
    rd_db = np.clip(_to_db(local_rd, reference), -45.0, 0.0)
    ranges_m = processed.range_axis_m[range_mask]
    velocities_m_s = processed.velocity_axis_m_s[velocity_mask]
    image = axis.imshow(
        rd_db,
        origin="lower",
        aspect="auto",
        extent=[ranges_m[0] / 1e3, ranges_m[-1] / 1e3, velocities_m_s[0], velocities_m_s[-1]],
        cmap="turbo",
        vmin=-45.0,
        vmax=0.0,
        interpolation="nearest",
    )
    velocity_index = int(
        np.argmin(np.abs(processed.velocity_axis_m_s - result.metrics.global_peak_velocity_m_s))
    )
    amplitudes = np.abs(processed.range_doppler[velocity_index, range_mask])
    peak_indices = _local_false_target_peaks(ranges_m, amplitudes, radar)
    if peak_indices.size:
        axis.plot(
            ranges_m[peak_indices] / 1e3,
            np.full(peak_indices.size, result.metrics.global_peak_velocity_m_s),
            linestyle="none",
            marker="x",
            markersize=5.5,
            markeredgewidth=1.2,
            color="white",
            label="假目标点列",
        )
    axis.set(
        xlabel="距离（km）",
        ylabel="径向速度（m/s）",
        title="ISRJ局部距离-多普勒点列",
    )
    axis.legend(loc="upper right")
    return image


def save_range_doppler_2d(
    result: SimulationResult,
    target: TargetConfig,
    plot_config: PlotConfig,
    output_dir: str | Path,
) -> Path:
    """Save a standalone high-resolution range-Doppler heatmap."""
    configure_chinese_font()
    scenario_dir = Path(output_dir) / result.scenario
    scenario_dir.mkdir(parents=True, exist_ok=True)
    path = scenario_dir / "range_doppler_2d.png"
    range_km, velocity_m_s, rd_db = _range_doppler_chart_data(result, plot_config)

    figure, axis = plt.subplots(figsize=(12, 7), facecolor="#FCFCFD")
    figure.subplots_adjust(left=0.09, right=0.88, bottom=0.12, top=0.84)
    axis.set_facecolor("#FFFFFF")
    image = axis.imshow(
        rd_db,
        origin="lower",
        aspect="auto",
        extent=[range_km[0], range_km[-1], velocity_m_s[0], velocity_m_s[-1]],
        cmap="turbo",
        vmin=plot_config.db_min,
        vmax=plot_config.db_max,
        interpolation="nearest",
    )
    axis.plot(
        target.range_m / 1e3,
        target.velocity_m_s,
        marker="o",
        markersize=8,
        markerfacecolor="none",
        markeredgecolor="white",
        markeredgewidth=1.4,
        linestyle="none",
        label="真实目标",
    )
    axis.set_xlabel("距离（km）")
    axis.set_ylabel("径向速度（m/s）")
    axis.legend(loc="upper right", frameon=True, framealpha=0.9)
    colorbar = figure.colorbar(image, ax=axis, pad=0.025)
    colorbar.set_label("相对幅度（dB）")
    _add_standalone_header(
        figure,
        f"{SCENARIO_TITLES[result.scenario]}：二维距离-多普勒图",
        "横轴为距离，纵轴为径向速度；幅度相对于理想无干扰目标峰值归一化。",
        left=0.09,
    )
    figure.savefig(path, dpi=plot_config.dpi, facecolor=figure.get_facecolor())
    return path


def save_range_doppler_zoom(
    result: SimulationResult,
    target: TargetConfig,
    plot_config: PlotConfig,
    output_dir: str | Path,
) -> Path:
    """Save a local range-Doppler heatmap around the relevant discrete peak cluster."""
    configure_chinese_font()
    scenario_dir = Path(output_dir) / result.scenario
    scenario_dir.mkdir(parents=True, exist_ok=True)
    path = scenario_dir / "range_doppler_zoom.png"
    processed = result.processing
    jammer_centred = result.scenario in {"comb_spectrum", "isrj"}
    centre_range_m = result.metrics.global_peak_range_m if jammer_centred else target.range_m
    centre_velocity_m_s = (
        result.metrics.global_peak_velocity_m_s if jammer_centred else target.velocity_m_s
    )
    range_half_width_m = plot_config.rd_zoom_range_half_width_m
    if result.scenario == "isrj":
        range_half_width_m = max(range_half_width_m, 900.0)
    range_mask = (
        np.abs(processed.range_axis_m - centre_range_m)
        <= range_half_width_m
    )
    velocity_mask = (
        np.abs(processed.velocity_axis_m_s - centre_velocity_m_s)
        <= plot_config.rd_zoom_velocity_half_width_m_s
    )
    if not np.any(range_mask) or not np.any(velocity_mask):
        raise ValueError("The configured zoom window does not contain any range-Doppler bins")
    range_km = processed.range_axis_m[range_mask] / 1e3
    velocity_m_s = processed.velocity_axis_m_s[velocity_mask]
    local_rd = processed.range_doppler[np.ix_(velocity_mask, range_mask)]
    if result.scenario == "isrj":
        display_reference = max(float(np.max(np.abs(local_rd))), np.finfo(float).tiny)
        rd_db = np.clip(_to_db(local_rd, display_reference), -45.0, 0.0)
        vmin, vmax = -45.0, 0.0
        colorbar_label = "局部归一化幅度（dB）"
    else:
        rd_db = _to_db(local_rd, result.reference_peak)
        rd_db = np.clip(rd_db, plot_config.db_min, plot_config.db_max)
        vmin, vmax = plot_config.db_min, plot_config.db_max
        colorbar_label = "相对幅度（dB）"

    figure, axis = plt.subplots(figsize=(12, 6.5), facecolor="#FCFCFD")
    figure.subplots_adjust(left=0.09, right=0.88, bottom=0.13, top=0.82)
    image = axis.imshow(
        rd_db,
        origin="lower",
        aspect="auto",
        extent=[range_km[0], range_km[-1], velocity_m_s[0], velocity_m_s[-1]],
        cmap="turbo",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    if jammer_centred:
        axis.plot(
            centre_range_m / 1e3,
            centre_velocity_m_s,
            marker="x",
            markersize=9,
            markeredgecolor="white",
            markeredgewidth=1.5,
            linestyle="none",
            label="主干扰峰",
        )
        chart_title = f"{SCENARIO_TITLES[result.scenario]}：干扰假目标簇局部距离-多普勒图"
        if result.scenario == "isrj":
            chart_subtitle = "局部窗口与局部色标用于突出同一速度附近的离散距离假目标点列。"
        else:
            chart_subtitle = "局部窗口以主干扰峰为中心，突出同一速度附近的离散距离假目标结构。"
    else:
        axis.plot(
            target.range_m / 1e3,
            target.velocity_m_s,
            marker="o",
            markersize=9,
            markerfacecolor="none",
            markeredgecolor="white",
            markeredgewidth=1.5,
            linestyle="none",
            label="真实目标",
        )
        chart_title = f"{SCENARIO_TITLES[result.scenario]}：目标附近局部距离-多普勒图"
        chart_subtitle = "局部放大真实目标及其左右贝塞尔边带映射，便于辨认对称、等间隔距离假目标。"
    axis.set_xlabel("距离（km）")
    axis.set_ylabel("径向速度（m/s）")
    axis.legend(loc="upper right", frameon=True, framealpha=0.9)
    colorbar = figure.colorbar(image, ax=axis, pad=0.025)
    colorbar.set_label(colorbar_label)
    _add_standalone_header(
        figure,
        chart_title,
        chart_subtitle,
        left=0.09,
    )
    figure.savefig(path, dpi=plot_config.dpi, facecolor=figure.get_facecolor())
    return path


def save_range_doppler_3d(
    result: SimulationResult,
    target: TargetConfig,
    plot_config: PlotConfig,
    output_dir: str | Path,
) -> Path:
    """Save a standalone 3D range-Doppler surface plot."""
    configure_chinese_font()
    scenario_dir = Path(output_dir) / result.scenario
    scenario_dir.mkdir(parents=True, exist_ok=True)
    path = scenario_dir / "range_doppler_3d.png"
    full_range_km, velocity_m_s, full_rd_db = _range_doppler_chart_data(result, plot_config)
    target_range_index = int(np.argmin(np.abs(full_range_km - target.range_m / 1e3)))
    target_velocity_index = int(np.argmin(np.abs(velocity_m_s - target.velocity_m_s)))
    target_db = float(full_rd_db[target_velocity_index, target_range_index])
    range_km, rd_db = _peak_preserving_range_downsample(
        full_range_km,
        full_rd_db,
        plot_config.rd_3d_max_range_bins,
    )
    range_grid, velocity_grid = np.meshgrid(range_km, velocity_m_s)

    figure = plt.figure(figsize=(13, 8), facecolor="#FCFCFD")
    axis = figure.add_subplot(111, projection="3d")
    figure.subplots_adjust(left=0.04, right=0.91, bottom=0.08, top=0.84)
    surface = axis.plot_surface(
        range_grid,
        velocity_grid,
        rd_db,
        cmap="turbo",
        norm=colors.Normalize(vmin=plot_config.db_min, vmax=plot_config.db_max),
        linewidth=0,
        antialiased=True,
        shade=False,
        rcount=velocity_m_s.size,
        ccount=range_km.size,
    )
    axis.contour(
        range_grid,
        velocity_grid,
        rd_db,
        zdir="z",
        offset=plot_config.db_min,
        levels=12,
        cmap="turbo",
        linewidths=0.55,
        alpha=0.55,
    )
    axis.set_xlabel("距离（km）", labelpad=10)
    axis.set_ylabel("径向速度（m/s）", labelpad=10)
    axis.set_zlabel("相对幅度（dB）", labelpad=8)
    axis.set_xlim(float(range_km[0]), float(range_km[-1]))
    axis.set_ylim(float(velocity_m_s[0]), float(velocity_m_s[-1]))
    axis.set_zlim(plot_config.db_min, plot_config.db_max)
    axis.scatter(
        [target.range_m / 1e3],
        [target.velocity_m_s],
        [target_db],
        s=56,
        marker="o",
        facecolors="none",
        edgecolors="#1F2430",
        linewidths=1.5,
        depthshade=False,
        label="真实目标",
    )
    axis.view_init(elev=plot_config.rd_3d_elevation_deg, azim=plot_config.rd_3d_azimuth_deg)
    axis.set_box_aspect((1.7, 1.0, 0.72))
    axis.grid(True, color="#E6E8F0", linewidth=0.6)
    axis.legend(loc="upper left", frameon=True, framealpha=0.9)
    figure.colorbar(surface, ax=axis, shrink=0.68, pad=0.08, label="相对幅度（dB）")
    _add_standalone_header(
        figure,
        f"{SCENARIO_TITLES[result.scenario]}：三维距离-多普勒图",
        "曲面高度与颜色均表示相对幅度；距离向采用峰值保真降采样以保持窄峰可见。",
        left=0.08,
    )
    figure.savefig(path, dpi=plot_config.dpi, facecolor=figure.get_facecolor())
    return path


def save_diagnostics(
    result: SimulationResult,
    radar: RadarConfig,
    target: TargetConfig,
    plot_config: PlotConfig,
    output_dir: str | Path,
) -> Path:
    configure_chinese_font()
    scenario_dir = Path(output_dir) / result.scenario
    scenario_dir.mkdir(parents=True, exist_ok=True)
    path = scenario_dir / "diagnostics.png"
    figure, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    title = SCENARIO_TITLES[result.scenario]
    figure.suptitle(f"{title}：LFM雷达仿真结果", fontsize=16)

    diagnostic = result.target_echo[0] if result.scenario == "baseline" else result.jammer[0]
    if result.scenario == "isrj":
        _plot_isrj_time_domain(axes[0, 0], diagnostic, radar)
    else:
        time_us = np.arange(radar.samples_per_pri) / radar.sampling_rate_hz * 1e6
        axes[0, 0].plot(time_us, np.real(diagnostic), linewidth=0.7, label="实部")
        axes[0, 0].plot(time_us, np.abs(diagnostic), linewidth=1.0, alpha=0.8, label="包络")
        axes[0, 0].set(xlabel="快时间（μs）", ylabel="归一化幅度", title="干扰/回波时域波形")
        axes[0, 0].legend(loc="upper right")
        axes[0, 0].grid(alpha=0.25)

    spectrum_signal = diagnostic if np.any(diagnostic) else transmit_pulse(radar)
    spectrum = np.fft.fftshift(np.fft.fft(spectrum_signal))
    frequency_mhz = np.fft.fftshift(np.fft.fftfreq(spectrum_signal.size, 1.0 / radar.sampling_rate_hz)) / 1e6
    spectrum_db = _to_db(spectrum, max(float(np.max(np.abs(spectrum))), np.finfo(float).tiny))
    axes[0, 1].plot(frequency_mhz, spectrum_db, linewidth=0.8)
    axes[0, 1].set(xlabel="基带频率（MHz）", ylabel="相对幅度（dB）", title="频谱")
    axes[0, 1].set_ylim(-80, 5)
    axes[0, 1].grid(alpha=0.25)

    processed = result.processing
    range_mask = (processed.range_axis_m >= plot_config.range_min_m) & (
        processed.range_axis_m <= plot_config.range_max_m
    )
    if result.scenario == "isrj":
        _plot_isrj_range_profile(axes[1, 0], result, radar, target, plot_config)
    else:
        profile_db = _to_db(processed.range_profile, result.range_reference_peak)
        axes[1, 0].plot(processed.range_axis_m[range_mask] / 1e3, profile_db[range_mask], linewidth=0.8)
        axes[1, 0].axvline(target.range_m / 1e3, color="tab:red", linestyle="--", label="真实目标")
        axes[1, 0].set(xlabel="距离（km）", ylabel="相对幅度（dB）", title="脉冲压缩距离像")
        axes[1, 0].set_ylim(plot_config.db_min, plot_config.db_max)
        axes[1, 0].legend(loc="upper right")
        axes[1, 0].grid(alpha=0.25)

    if result.scenario == "isrj":
        image = _plot_isrj_range_doppler(axes[1, 1], result, radar, plot_config)
        colorbar_label = "局部归一化幅度（dB）"
    else:
        rd_db = _to_db(processed.range_doppler[:, range_mask], result.reference_peak)
        image = axes[1, 1].imshow(
            rd_db,
            origin="lower",
            aspect="auto",
            extent=[
                processed.range_axis_m[range_mask][0] / 1e3,
                processed.range_axis_m[range_mask][-1] / 1e3,
                processed.velocity_axis_m_s[0],
                processed.velocity_axis_m_s[-1],
            ],
            cmap="turbo",
            vmin=plot_config.db_min,
            vmax=plot_config.db_max,
        )
        axes[1, 1].plot(target.range_m / 1e3, target.velocity_m_s, "wo", markerfacecolor="none", label="真实目标")
        axes[1, 1].set(xlabel="距离（km）", ylabel="径向速度（m/s）", title="距离-多普勒图")
        axes[1, 1].legend(loc="upper right")
        colorbar_label = "相对幅度（dB）"
    figure.colorbar(image, ax=axes[1, 1], label=colorbar_label)

    figure.savefig(path, dpi=plot_config.dpi)
    return path


def show_all() -> None:
    plt.show()


def close_all() -> None:
    plt.close("all")
