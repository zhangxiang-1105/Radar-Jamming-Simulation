from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
from scipy import signal

from radar_jamming.config import SCENARIOS, load_config
from radar_jamming.jammers import generate_jammer
from radar_jamming.processing import range_doppler_process
from radar_jamming.plotting import close_all, save_diagnostics, save_range_doppler_2d, save_range_doppler_3d
from radar_jamming.signals import active_power, transmit_pulse
from radar_jamming.simulation import run_scenario


@pytest.fixture(scope="module")
def config():
    loaded = load_config("configs/default.yaml")
    loaded.plot.show = False
    return loaded


def test_lfm_pulse_dimensions_and_constant_envelope(config):
    pulse = transmit_pulse(config.radar)
    assert pulse.size == config.radar.pulse_samples
    assert np.allclose(np.abs(pulse), 1.0)


def test_baseline_localises_point_target_within_one_bin(config):
    result = run_scenario(config, "baseline")
    metrics = result.metrics
    range_bin = 299_792_458.0 / (2.0 * config.radar.sampling_rate_hz)
    velocity_bin = config.radar.wavelength_m * config.radar.prf_hz / (2.0 * config.radar.pulses)
    assert abs(metrics.global_peak_range_m - config.target.range_m) <= range_bin
    assert abs(metrics.global_peak_velocity_m_s - config.target.velocity_m_s) <= velocity_bin


@pytest.mark.parametrize("scenario", SCENARIOS[1:])
def test_jammer_jsr_matches_configuration(config, scenario):
    result = run_scenario(config, scenario)
    assert result.metrics.measured_jsr_db == pytest.approx(
        result.metrics.configured_jsr_db,
        abs=0.1,
    )
    assert np.all(np.isfinite(result.processing.range_doppler))


def test_noise_fm_is_constant_envelope(config):
    rng = np.random.default_rng(1)
    jammer = generate_jammer(
        "fm_noise",
        config.radar,
        config.target,
        config.jammers["fm_noise"],
        rng,
    )
    assert np.std(np.abs(jammer)) < 1e-10


def test_am_noise_has_varying_envelope(config):
    jammer = generate_jammer(
        "am_noise",
        config.radar,
        config.target,
        config.jammers["am_noise"],
        np.random.default_rng(10),
    )
    assert np.std(np.abs(jammer)) > 0.1 * np.mean(np.abs(jammer))


def test_am_noise_suppresses_residual_carrier(config):
    jammer = generate_jammer(
        "am_noise",
        config.radar,
        config.target,
        config.jammers["am_noise"],
        np.random.default_rng(13),
    )
    rms = np.sqrt(np.mean(np.abs(jammer) ** 2))
    assert abs(np.mean(jammer)) / rms < 0.02


def test_am_noise_spreads_energy_across_doppler(config):
    jammer = generate_jammer(
        "am_noise",
        config.radar,
        config.target,
        config.jammers["am_noise"],
        np.random.default_rng(14),
    )
    rd = np.abs(range_doppler_process(jammer, config.radar).range_doppler)
    doppler_energy = np.sum(rd**2, axis=1)
    assert np.max(doppler_energy) / np.median(doppler_energy) < 3.0


def test_default_am_noise_masks_target_in_range_doppler(config):
    metrics = run_scenario(config, "am_noise").metrics
    assert metrics.target_cell_db - metrics.rd_floor_db < 3.0


def test_comb_spectrum_creates_range_spaced_false_targets_at_one_velocity(config):
    jammer = generate_jammer(
        "comb_spectrum",
        config.radar,
        config.target,
        config.jammers["comb_spectrum"],
        np.random.default_rng(11),
    )
    processed = range_doppler_process(jammer, config.radar)
    magnitude = np.abs(processed.range_doppler)
    params = config.jammers["comb_spectrum"]
    count = int(params["tone_count"])
    centre = float(params.get("centre_offset_hz", 0.0))
    offsets = (np.arange(count) - (count - 1) / 2.0) * float(params["tone_spacing_hz"]) + centre
    base_range = config.target.range_m + (
        299_792_458.0 * float(params.get("repeater_delay_s", 1.0e-5)) / 2.0
    )
    expected_ranges = np.sort(
        base_range - 299_792_458.0 * offsets / (2.0 * config.radar.chirp_rate_hz_s)
    )
    expected_velocity = config.target.velocity_m_s + (
        config.radar.wavelength_m * float(params.get("slow_doppler_shift_hz", 0.0)) / 2.0
    )
    velocity_bin = config.radar.wavelength_m * config.radar.prf_hz / (2.0 * config.radar.pulses)
    range_tolerance = 2.0 * config.radar.range_resolution_m

    detected_ranges = []
    detected_velocities = []
    for expected_range in expected_ranges:
        range_index = int(np.argmin(np.abs(processed.range_axis_m - expected_range)))
        local = magnitude[:, max(0, range_index - 2) : range_index + 3]
        local_peak = np.unravel_index(int(np.argmax(local)), local.shape)
        detected_velocities.append(processed.velocity_axis_m_s[local_peak[0]])
        detected_ranges.append(processed.range_axis_m[max(0, range_index - 2) + local_peak[1]])

    assert np.all(np.abs(np.asarray(detected_ranges) - expected_ranges) <= range_tolerance)
    assert np.all(np.abs(np.asarray(detected_velocities) - expected_velocity) <= velocity_bin)
    assert np.allclose(
        np.diff(expected_ranges),
        299_792_458.0 * float(params["tone_spacing_hz"]) / (2.0 * config.radar.chirp_rate_hz_s),
    )
    common_velocity_index = int(np.argmin(np.abs(processed.velocity_axis_m_s - expected_velocity)))
    range_window = (processed.range_axis_m >= expected_ranges[0] - range_tolerance) & (
        processed.range_axis_m <= expected_ranges[-1] + range_tolerance
    )
    false_target_line = magnitude[common_velocity_index, range_window]
    spacing_bins = int(round(np.diff(expected_ranges).mean() / np.diff(processed.range_axis_m).mean()))
    false_target_peaks, _ = signal.find_peaks(
        false_target_line,
        distance=max(1, int(0.6 * spacing_bins)),
        prominence=0.1 * np.max(false_target_line),
    )
    assert false_target_peaks.size == count


def test_comb_spectrum_does_not_form_a_range_wide_ridge(config):
    jammer = generate_jammer(
        "comb_spectrum",
        config.radar,
        config.target,
        config.jammers["comb_spectrum"],
        np.random.default_rng(11),
    )
    processed = range_doppler_process(jammer, config.radar)
    magnitude = np.abs(processed.range_doppler)
    velocity_index = int(np.argmax(np.sum(magnitude**2, axis=1)))
    range_line = magnitude[velocity_index]
    assert np.count_nonzero(range_line >= 0.5 * np.max(range_line)) < 100


def test_isrj_has_expected_sampling_duty_cycle(config):
    rng = np.random.default_rng(2)
    params = deepcopy(config.jammers["isrj"])
    params["repeat_count"] = 1
    jammer = generate_jammer("isrj", config.radar, config.target, params, rng)
    first_pulse_active = np.count_nonzero(np.abs(jammer[0]) > 0)
    expected = config.radar.pulse_samples * (
        params["slice_width_s"] / params["sampling_period_s"]
    )
    assert first_pulse_active == pytest.approx(expected, rel=0.25)


def test_default_isrj_keeps_visible_sampling_gaps(config):
    jammer = generate_jammer(
        "isrj",
        config.radar,
        config.target,
        config.jammers["isrj"],
        np.random.default_rng(19),
    )
    active_indices = np.flatnonzero(np.abs(jammer[0]) > 0)
    active_span = active_indices[-1] - active_indices[0] + 1
    assert active_indices.size / active_span < 0.35


def test_isrj_repeat_count_changes_retransmitted_waveform(config):
    single_params = deepcopy(config.jammers["isrj"])
    single_params["repeat_count"] = 1
    single_params["repeat_interval_s"] = 5.0e-7
    repeated_params = deepcopy(single_params)
    repeated_params["repeat_count"] = 5
    single = generate_jammer("isrj", config.radar, config.target, single_params, np.random.default_rng(20))
    repeated = generate_jammer("isrj", config.radar, config.target, repeated_params, np.random.default_rng(20))
    assert not np.allclose(single, repeated)


def test_isrj_creates_five_clear_false_targets_at_one_velocity(config):
    jammer = generate_jammer(
        "isrj",
        config.radar,
        config.target,
        config.jammers["isrj"],
        np.random.default_rng(21),
    )
    processed = range_doppler_process(jammer, config.radar)
    magnitude = np.abs(processed.range_doppler)
    expected_velocity = config.target.velocity_m_s
    velocity_index = int(np.argmin(np.abs(processed.velocity_axis_m_s - expected_velocity)))
    base_range = config.target.range_m + (
        299_792_458.0 * config.jammers["isrj"]["repeater_delay_s"] / 2.0
    )
    range_mask = (processed.range_axis_m >= base_range - 800.0) & (
        processed.range_axis_m <= base_range + 800.0
    )
    range_line = magnitude[velocity_index, range_mask]
    range_values = processed.range_axis_m[range_mask]
    distance_bins = max(
        1,
        int(round(2.0 * config.radar.range_resolution_m / np.diff(processed.range_axis_m).mean())),
    )
    peaks, properties = signal.find_peaks(
        range_line,
        distance=distance_bins,
        prominence=0.15 * np.max(range_line),
    )
    assert peaks.size >= 5
    strongest = np.argsort(properties["prominences"])[-7:]
    peak_ranges = np.sort(range_values[peaks[strongest]])
    assert np.median(np.diff(peak_ranges)) >= 3.0 * config.radar.range_resolution_m

    for peak_range in peak_ranges:
        range_index = int(np.argmin(np.abs(processed.range_axis_m - peak_range)))
        local_velocity = processed.velocity_axis_m_s[int(np.argmax(magnitude[:, range_index]))]
        velocity_bin = config.radar.wavelength_m * config.radar.prf_hz / (2.0 * config.radar.pulses)
        assert abs(local_velocity - expected_velocity) <= velocity_bin


def test_frequency_shift_creates_displaced_false_peak(config):
    result = run_scenario(config, "frequency_shift")
    false_range = result.metrics.global_peak_range_m
    false_velocity = result.metrics.global_peak_velocity_m_s
    expected_base_range = config.target.range_m + 299_792_458.0 * config.jammers["frequency_shift"]["repeater_delay_s"] / 2.0
    expected_range_offset = (
        299_792_458.0
        * config.jammers["frequency_shift"]["fast_frequency_shift_hz"]
        / (2.0 * config.radar.chirp_rate_hz_s)
    )
    expected_velocity = config.target.velocity_m_s + (
        config.radar.wavelength_m * config.jammers["frequency_shift"]["slow_doppler_shift_hz"] / 2.0
    )
    range_tolerance = 2.0 * config.radar.range_resolution_m
    velocity_tolerance = config.radar.wavelength_m * config.radar.prf_hz / (2.0 * config.radar.pulses)
    assert min(
        abs(false_range - (expected_base_range - expected_range_offset)),
        abs(false_range - (expected_base_range + expected_range_offset)),
    ) <= range_tolerance
    assert abs(false_velocity - expected_velocity) <= velocity_tolerance


def test_cosine_phase_creates_bessel_spaced_false_targets(config):
    jammer = generate_jammer(
        "cosine_phase",
        config.radar,
        config.target,
        config.jammers["cosine_phase"],
        np.random.default_rng(12),
    )
    processed = range_doppler_process(jammer, config.radar)
    profile = np.max(np.abs(processed.range_doppler), axis=0)
    peaks, properties = signal.find_peaks(profile, height=0.2 * np.max(profile), distance=5)
    peak_ranges = processed.range_axis_m[peaks]
    base_range = config.target.range_m + (
        299_792_458.0 * config.jammers["cosine_phase"]["repeater_delay_s"] / 2.0
    )
    expected_spacing = (
        299_792_458.0
        * config.jammers["cosine_phase"]["modulation_frequency_hz"]
        / (2.0 * config.radar.chirp_rate_hz_s)
    )
    tolerance = 2.0 * config.radar.range_resolution_m
    assert np.min(np.abs(peak_ranges - (base_range - expected_spacing))) <= tolerance
    assert np.min(np.abs(peak_ranges - (base_range + expected_spacing))) <= tolerance


def test_cosine_phase_creates_six_symmetric_peaks_around_true_target(config):
    params = config.jammers["cosine_phase"]
    assert float(params["repeater_delay_s"]) == 0.0
    jammer = generate_jammer(
        "cosine_phase",
        config.radar,
        config.target,
        params,
        np.random.default_rng(22),
    )
    processed = range_doppler_process(jammer, config.radar)
    velocity_index = int(np.argmin(np.abs(processed.velocity_axis_m_s - config.target.velocity_m_s)))
    profile = np.abs(processed.range_doppler[velocity_index])
    neighbourhood = (processed.range_axis_m >= config.target.range_m - 600.0) & (
        processed.range_axis_m <= config.target.range_m + 600.0
    )
    local_ranges = processed.range_axis_m[neighbourhood]
    local_profile = profile[neighbourhood]
    peaks, _ = signal.find_peaks(
        local_profile,
        prominence=0.08 * np.max(local_profile),
        distance=8,
    )
    peak_ranges = local_ranges[peaks]
    assert peak_ranges.size == 6
    offsets = peak_ranges - config.target.range_m
    assert np.all(offsets[:3] < 0.0)
    assert np.all(offsets[3:] > 0.0)
    assert np.allclose(offsets[:3], -offsets[:2:-1], atol=config.radar.range_resolution_m)
    expected_spacing = (
        299_792_458.0
        * params["modulation_frequency_hz"]
        / (2.0 * config.radar.chirp_rate_hz_s)
    )
    assert np.allclose(
        np.abs(offsets),
        np.asarray([3, 2, 1, 1, 2, 3]) * expected_spacing,
        atol=2.0 * config.radar.range_resolution_m,
    )
    centre_index = int(np.argmin(np.abs(processed.range_axis_m - config.target.range_m)))
    assert profile[centre_index] < 0.25 * np.max(local_profile)


@pytest.mark.parametrize("scenario", ("cosine_phase", "isrj", "comb_spectrum"))
def test_discrete_false_target_zoom_plot_is_written(config, tmp_path, scenario):
    from radar_jamming.plotting import save_range_doppler_zoom

    result = run_scenario(config, scenario)
    plot_config = deepcopy(config.plot)
    plot_config.dpi = 60
    path = save_range_doppler_zoom(result, config.target, plot_config, tmp_path)
    assert path.is_file() and path.stat().st_size > 10_000
    close_all()


def test_isrj_diagnostics_plot_is_written(config, tmp_path):
    result = run_scenario(config, "isrj")
    plot_config = deepcopy(config.plot)
    plot_config.dpi = 60
    path = save_diagnostics(result, config.radar, config.target, plot_config, tmp_path)
    assert path.is_file() and path.stat().st_size > 10_000
    close_all()


def test_deterministic_results(config):
    first = run_scenario(config, "am_noise")
    second = run_scenario(deepcopy(config), "am_noise")
    assert np.array_equal(first.received, second.received)
    assert active_power(first.jammer) == pytest.approx(active_power(second.jammer))


def test_standalone_range_doppler_plots_are_written(config, tmp_path):
    result = run_scenario(config, "baseline")
    plot_config = deepcopy(config.plot)
    plot_config.dpi = 60
    plot_config.rd_3d_max_range_bins = 80
    path_2d = save_range_doppler_2d(result, config.target, plot_config, tmp_path)
    path_3d = save_range_doppler_3d(result, config.target, plot_config, tmp_path)
    assert path_2d.is_file() and path_2d.stat().st_size > 10_000
    assert path_3d.is_file() and path_3d.stat().st_size > 10_000
    close_all()
