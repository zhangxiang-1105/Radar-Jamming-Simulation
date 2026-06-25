"""Suppressive and deceptive radar jammer models."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy import signal

from .config import RadarConfig, TargetConfig
from .signals import active_power, lfm_envelope, time_axes


def _absolute_time(radar: RadarConfig) -> np.ndarray:
    fast_time, slow_time = time_axes(radar)
    return slow_time[:, None] + fast_time[None, :]


def _bandlimited_noise(
    radar: RadarConfig,
    bandwidth_hz: float,
    rng: np.random.Generator,
) -> np.ndarray:
    total = radar.pulses * radar.samples_per_pri
    white = rng.standard_normal(total)
    cutoff_hz = min(max(bandwidth_hz / 2.0, 1.0), 0.49 * radar.sampling_rate_hz)
    sos = signal.butter(6, cutoff_hz, btype="lowpass", fs=radar.sampling_rate_hz, output="sos")
    coloured = signal.sosfilt(sos, white)
    coloured -= np.mean(coloured)
    standard_deviation = np.std(coloured)
    if standard_deviation == 0.0:
        raise ValueError("Band-limited noise generator produced zero variance")
    return (coloured / standard_deviation).reshape(radar.pulses, radar.samples_per_pri)


def _scale_to_jsr(
    jammer: np.ndarray,
    target: TargetConfig,
    jsr_db: float,
) -> np.ndarray:
    power = active_power(jammer)
    if power <= 0.0:
        raise ValueError("Jammer waveform has zero active power")
    desired_power = target.amplitude**2 * 10.0 ** (jsr_db / 10.0)
    return jammer * np.sqrt(desired_power / power)


def _delayed_lfm(
    radar: RadarConfig,
    target: TargetConfig,
    repeater_delay_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fast_time, slow_time = time_axes(radar)
    target_delay_s = 2.0 * target.range_m / 299_792_458.0
    relative_time = fast_time[None, :] - target_delay_s - repeater_delay_s
    base = lfm_envelope(relative_time, radar)
    return base, relative_time, slow_time[:, None]


def am_noise(
    radar: RadarConfig,
    target: TargetConfig,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate suppressed-carrier noise amplitude-modulation interference.

    In complex baseband the real, band-limited Gaussian process modulates the
    carrier amplitude.  ``carrier_leakage`` optionally restores a deterministic
    carrier component for comparison experiments; suppression jamming should
    normally leave it at zero so energy is spread across Doppler.
    """
    noise = _bandlimited_noise(radar, float(params["noise_bandwidth_hz"]), rng)
    modulation_index = float(params.get("modulation_index", 1.0))
    carrier_leakage = float(params.get("carrier_leakage", 0.0))
    if modulation_index <= 0.0:
        raise ValueError("AM noise modulation_index must be positive")
    if carrier_leakage < 0.0:
        raise ValueError("AM noise carrier_leakage cannot be negative")
    envelope = carrier_leakage + modulation_index * noise
    carrier = np.exp(1j * 2.0 * np.pi * float(params.get("carrier_offset_hz", 0.0)) * _absolute_time(radar))
    return _scale_to_jsr(envelope * carrier, target, float(params["jsr_db"]))


def fm_noise(
    radar: RadarConfig,
    target: TargetConfig,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    modulating_noise = _bandlimited_noise(radar, float(params["noise_bandwidth_hz"]), rng).ravel()
    deviation_hz = float(params["deviation_hz"])
    random_phase = 2.0 * np.pi * deviation_hz * np.cumsum(modulating_noise) / radar.sampling_rate_hz
    carrier_phase = 2.0 * np.pi * float(params.get("carrier_offset_hz", 0.0)) * _absolute_time(radar).ravel()
    raw = np.exp(1j * (carrier_phase + random_phase)).reshape(radar.pulses, radar.samples_per_pri)
    return _scale_to_jsr(raw, target, float(params["jsr_db"]))


def comb_spectrum(
    radar: RadarConfig,
    target: TargetConfig,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a coherent comb of frequency-shifted LFM repeater copies.

    Fast-time frequency offsets map to separated range-compression peaks,
    while one shared slow-time phase keeps all false targets in the same
    Doppler cell.  This is intentionally pulse-gated; continuous CW tones
    would produce a range-wide ridge rather than discrete false targets.
    """
    count = int(params["tone_count"])
    if count < 2:
        raise ValueError("Comb-spectrum interference requires at least two tones")
    spacing_hz = float(params["tone_spacing_hz"])
    centre_hz = float(params.get("centre_offset_hz", 0.0))
    offsets = (np.arange(count) - (count - 1) / 2.0) * spacing_hz + centre_hz
    phase_mode = str(params.get("phase_mode", "coherent")).lower()
    if phase_mode == "coherent":
        phases = np.zeros(count)
    elif phase_mode == "random":
        phases = rng.uniform(0.0, 2.0 * np.pi, count)
    else:
        raise ValueError("Comb-spectrum phase_mode must be 'coherent' or 'random'")

    base, relative_time, slow_time = _delayed_lfm(
        radar,
        target,
        float(params["repeater_delay_s"]),
    )
    fast_time_comb = np.zeros_like(base, dtype=np.complex128)
    for offset_hz, phase in zip(offsets, phases, strict=True):
        fast_time_comb += base * np.exp(1j * (2.0 * np.pi * offset_hz * relative_time + phase))
    fast_time_comb /= np.sqrt(count)

    target_doppler_hz = 2.0 * target.velocity_m_s / radar.wavelength_m
    slow_doppler_hz = float(params.get("slow_doppler_shift_hz", 0.0))
    common_slow_phase = np.exp(1j * 2.0 * np.pi * (target_doppler_hz + slow_doppler_hz) * slow_time)
    raw = fast_time_comb * common_slow_phase
    return _scale_to_jsr(raw, target, float(params["jsr_db"]))


def frequency_shift(
    radar: RadarConfig,
    target: TargetConfig,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    del rng
    base, relative_time, slow_time = _delayed_lfm(radar, target, float(params["repeater_delay_s"]))
    fast_shift_hz = float(params["fast_frequency_shift_hz"])
    slow_shift_hz = float(params["slow_doppler_shift_hz"])
    target_doppler_hz = 2.0 * target.velocity_m_s / radar.wavelength_m
    phase = 2.0 * np.pi * fast_shift_hz * relative_time
    phase = phase + 2.0 * np.pi * (target_doppler_hz + slow_shift_hz) * slow_time
    return _scale_to_jsr(base * np.exp(1j * phase), target, float(params["jsr_db"]))


def isrj(
    radar: RadarConfig,
    target: TargetConfig,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate repetitive interrupted-sampling repeater jamming.

    The intercepted LFM pulse is periodically sampled, and the gated waveform
    is coherently retransmitted several times at fixed fast-time delays.  All
    copies share a common slow-time Doppler so the resulting range false
    targets remain aligned in one velocity cell.
    """
    del rng
    fast_time, slow_time = time_axes(radar)
    slow_time = slow_time[:, None]
    target_delay_s = 2.0 * target.range_m / 299_792_458.0
    repeater_delay_s = float(params["repeater_delay_s"])
    sampling_period_s = float(params["sampling_period_s"])
    slice_width_s = float(params["slice_width_s"])
    repeat_count = int(params.get("repeat_count", 1))
    repeat_interval_s = float(params.get("repeat_interval_s", 0.0))
    if not 0.0 < slice_width_s < sampling_period_s:
        raise ValueError("ISRJ slice width must be between zero and its sampling period")
    if repeat_count < 1:
        raise ValueError("ISRJ repeat_count must be at least one")
    if repeat_interval_s < 0.0 or (repeat_count > 1 and repeat_interval_s == 0.0):
        raise ValueError("ISRJ repeat_interval_s must be positive when repeat_count exceeds one")

    repeated_fast_time = np.zeros((1, radar.samples_per_pri), dtype=np.complex128)
    for repeat_index in range(repeat_count):
        relative_time = (
            fast_time[None, :]
            - target_delay_s
            - repeater_delay_s
            - repeat_index * repeat_interval_s
        )
        base = lfm_envelope(relative_time, radar)
        active = (relative_time >= 0.0) & (relative_time < radar.pulse_width_s)
        gate = (np.mod(np.maximum(relative_time, 0.0), sampling_period_s) < slice_width_s) & active
        repeated_fast_time += base * gate
    repeated_fast_time /= np.sqrt(repeat_count)

    target_doppler_hz = 2.0 * target.velocity_m_s / radar.wavelength_m
    slow_doppler_hz = float(params.get("slow_doppler_shift_hz", 0.0))
    raw = repeated_fast_time * np.exp(
        1j * 2.0 * np.pi * (target_doppler_hz + slow_doppler_hz) * slow_time
    )
    return _scale_to_jsr(raw, target, float(params["jsr_db"]))


def cosine_phase(
    radar: RadarConfig,
    target: TargetConfig,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    del rng
    base, relative_time, slow_time = _delayed_lfm(radar, target, float(params["repeater_delay_s"]))
    beta = float(params["modulation_index_rad"])
    modulation_hz = float(params["modulation_frequency_hz"])
    initial_phase = float(params.get("initial_phase_rad", 0.0))
    if beta <= 0.0:
        raise ValueError("Cosine-phase modulation_index_rad must be positive")
    if modulation_hz <= 0.0:
        raise ValueError("Cosine-phase modulation_frequency_hz must be positive")
    target_doppler_hz = 2.0 * target.velocity_m_s / radar.wavelength_m
    phase_modulation = beta * np.cos(2.0 * np.pi * modulation_hz * relative_time + initial_phase)
    slow_phase = 2.0 * np.pi * target_doppler_hz * slow_time
    return _scale_to_jsr(base * np.exp(1j * (phase_modulation + slow_phase)), target, float(params["jsr_db"]))


JAMMER_GENERATORS: dict[str, Callable[..., np.ndarray]] = {
    "am_noise": am_noise,
    "fm_noise": fm_noise,
    "comb_spectrum": comb_spectrum,
    "frequency_shift": frequency_shift,
    "isrj": isrj,
    "cosine_phase": cosine_phase,
}


def generate_jammer(
    scenario: str,
    radar: RadarConfig,
    target: TargetConfig,
    params: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    try:
        generator = JAMMER_GENERATORS[scenario]
    except KeyError as error:
        raise ValueError(f"Unknown jammer scenario: {scenario}") from error
    return generator(radar, target, params, rng)
