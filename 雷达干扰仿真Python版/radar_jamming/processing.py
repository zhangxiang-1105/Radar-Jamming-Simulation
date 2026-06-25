"""Matched filtering and range-Doppler processing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from .config import RadarConfig, SPEED_OF_LIGHT
from .signals import transmit_pulse


@dataclass
class ProcessingResult:
    range_compressed: np.ndarray
    range_doppler: np.ndarray
    range_axis_m: np.ndarray
    doppler_axis_hz: np.ndarray
    velocity_axis_m_s: np.ndarray
    range_profile: np.ndarray


def _window(name: str, length: int) -> np.ndarray:
    if name.lower() in {"none", "rect", "rectangular"}:
        return np.ones(length)
    return signal.get_window(name, length, fftbins=False)


def range_doppler_process(received: np.ndarray, radar: RadarConfig) -> ProcessingResult:
    """Apply linear matched filtering and slow-time Doppler FFT."""
    expected_shape = (radar.pulses, radar.samples_per_pri)
    if received.shape != expected_shape:
        raise ValueError(f"Received matrix shape {received.shape} does not match {expected_shape}")

    reference = transmit_pulse(radar)
    reference *= _window(radar.range_window, radar.pulse_samples)
    matched_filter = np.conj(reference[::-1])
    full = signal.fftconvolve(received, matched_filter[None, :], mode="full", axes=1)
    start = radar.pulse_samples - 1
    compressed = full[:, start : start + radar.samples_per_pri]

    slow_window = _window(radar.doppler_window, radar.pulses)[:, None]
    range_doppler = np.fft.fftshift(np.fft.fft(compressed * slow_window, axis=0), axes=0)
    doppler_axis_hz = np.fft.fftshift(np.fft.fftfreq(radar.pulses, d=1.0 / radar.prf_hz))
    velocity_axis_m_s = doppler_axis_hz * radar.wavelength_m / 2.0
    range_axis_m = np.arange(radar.samples_per_pri) * SPEED_OF_LIGHT / (2.0 * radar.sampling_rate_hz)
    range_profile = np.max(np.abs(compressed), axis=0)
    return ProcessingResult(
        range_compressed=compressed,
        range_doppler=range_doppler,
        range_axis_m=range_axis_m,
        doppler_axis_hz=doppler_axis_hz,
        velocity_axis_m_s=velocity_axis_m_s,
        range_profile=range_profile,
    )
