"""LFM waveform, point-target echo, and receiver noise generation."""

from __future__ import annotations

import numpy as np

from .config import RadarConfig, TargetConfig


def time_axes(radar: RadarConfig) -> tuple[np.ndarray, np.ndarray]:
    fast_time = np.arange(radar.samples_per_pri, dtype=float) / radar.sampling_rate_hz
    slow_time = np.arange(radar.pulses, dtype=float) / radar.prf_hz
    return fast_time, slow_time


def lfm_envelope(relative_time: np.ndarray, radar: RadarConfig) -> np.ndarray:
    """Evaluate the zero-centred-phase complex LFM pulse at arbitrary times."""
    mask = (relative_time >= 0.0) & (relative_time < radar.pulse_width_s)
    centred_time = relative_time - radar.pulse_width_s / 2.0
    phase = np.pi * radar.chirp_rate_hz_s * centred_time**2
    return mask.astype(float) * np.exp(1j * phase)


def transmit_pulse(radar: RadarConfig) -> np.ndarray:
    t = np.arange(radar.pulse_samples, dtype=float) / radar.sampling_rate_hz
    return lfm_envelope(t, radar)


def point_target_echo(
    radar: RadarConfig,
    target: TargetConfig,
) -> np.ndarray:
    """Generate a narrowband stop-and-hop point-target echo over one CPI."""
    fast_time, slow_time = time_axes(radar)
    delay_s = 2.0 * target.range_m / 299_792_458.0
    relative_time = fast_time[None, :] - delay_s
    pulse = lfm_envelope(relative_time, radar)
    doppler_hz = 2.0 * target.velocity_m_s / radar.wavelength_m
    absolute_time = slow_time[:, None] + fast_time[None, :]
    return target.amplitude * pulse * np.exp(1j * 2.0 * np.pi * doppler_hz * absolute_time)


def complex_awgn(
    shape: tuple[int, int],
    signal_amplitude: float,
    snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate complex AWGN relative to the active target-echo power."""
    noise_power = signal_amplitude**2 / (10.0 ** (snr_db / 10.0))
    unit_noise = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0)
    return np.sqrt(noise_power) * unit_noise


def active_power(signal: np.ndarray, threshold: float = 1e-12) -> float:
    mask = np.abs(signal) > threshold
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs(signal[mask]) ** 2))
