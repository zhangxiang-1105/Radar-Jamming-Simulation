"""End-to-end simulation orchestration and numerical metrics."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .config import SCENARIOS, SimulationConfig
from .jammers import generate_jammer
from .processing import ProcessingResult, range_doppler_process
from .signals import active_power, complex_awgn, point_target_echo


@dataclass
class SimulationMetrics:
    scenario: str
    configured_snr_db: float
    measured_snr_db: float
    configured_jsr_db: float | None
    measured_jsr_db: float | None
    global_peak_range_m: float
    global_peak_velocity_m_s: float
    target_cell_db: float
    strongest_false_peak_db: float
    peak_sidelobe_ratio_db: float
    rd_floor_db: float


@dataclass
class SimulationResult:
    scenario: str
    target_echo: np.ndarray
    jammer: np.ndarray
    noise: np.ndarray
    received: np.ndarray
    processing: ProcessingResult
    metrics: SimulationMetrics
    reference_peak: float
    range_reference_peak: float


def _db(value: float, reference: float) -> float:
    return float(20.0 * np.log10(max(value, np.finfo(float).tiny) / reference))


def _ideal_reference_peaks(config: SimulationConfig) -> tuple[float, float]:
    ideal = point_target_echo(config.radar, config.target)
    processed = range_doppler_process(ideal, config.radar)
    return (
        float(np.max(np.abs(processed.range_doppler))),
        float(np.max(processed.range_profile)),
    )


def _metrics(
    scenario: str,
    config: SimulationConfig,
    target_echo: np.ndarray,
    jammer: np.ndarray,
    noise: np.ndarray,
    processed: ProcessingResult,
    reference_peak: float,
) -> SimulationMetrics:
    magnitude = np.abs(processed.range_doppler)
    peak_index = np.unravel_index(int(np.argmax(magnitude)), magnitude.shape)
    target_range_index = int(np.argmin(np.abs(processed.range_axis_m - config.target.range_m)))
    target_velocity_index = int(np.argmin(np.abs(processed.velocity_axis_m_s - config.target.velocity_m_s)))
    target_value = float(magnitude[target_velocity_index, target_range_index])

    exclusion = np.ones(magnitude.shape, dtype=bool)
    velocity_lo = max(0, target_velocity_index - 2)
    velocity_hi = min(magnitude.shape[0], target_velocity_index + 3)
    range_lo = max(0, target_range_index - 3)
    range_hi = min(magnitude.shape[1], target_range_index + 4)
    exclusion[velocity_lo:velocity_hi, range_lo:range_hi] = False
    strongest_false = float(np.max(magnitude[exclusion]))

    target_power = active_power(target_echo)
    noise_power = float(np.mean(np.abs(noise) ** 2))
    measured_snr_db = 10.0 * np.log10(target_power / noise_power)
    configured_jsr = None
    measured_jsr = None
    if scenario != "baseline":
        configured_jsr = float(config.jammers[scenario]["jsr_db"])
        measured_jsr = 10.0 * np.log10(active_power(jammer) / target_power)

    floor_value = float(np.median(magnitude))
    return SimulationMetrics(
        scenario=scenario,
        configured_snr_db=config.noise.snr_db,
        measured_snr_db=float(measured_snr_db),
        configured_jsr_db=configured_jsr,
        measured_jsr_db=float(measured_jsr) if measured_jsr is not None else None,
        global_peak_range_m=float(processed.range_axis_m[peak_index[1]]),
        global_peak_velocity_m_s=float(processed.velocity_axis_m_s[peak_index[0]]),
        target_cell_db=_db(target_value, reference_peak),
        strongest_false_peak_db=_db(strongest_false, reference_peak),
        peak_sidelobe_ratio_db=float(_db(strongest_false, target_value)),
        rd_floor_db=_db(floor_value, reference_peak),
    )


def run_scenario(
    config: SimulationConfig,
    scenario: str,
    reference_peak: float | None = None,
    range_reference_peak: float | None = None,
) -> SimulationResult:
    """Run one deterministic baseline or jammer scenario."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; choose one of {SCENARIOS}")
    scenario_seed = config.seed + SCENARIOS.index(scenario) * 10_007
    rng = np.random.default_rng(scenario_seed)
    target_echo = point_target_echo(config.radar, config.target)
    noise = complex_awgn(target_echo.shape, config.target.amplitude, config.noise.snr_db, rng)
    if scenario == "baseline":
        jammer = np.zeros_like(target_echo)
    else:
        jammer = generate_jammer(scenario, config.radar, config.target, config.jammers[scenario], rng)
    received = target_echo + jammer + noise
    processed = range_doppler_process(received, config.radar)
    if reference_peak is None or range_reference_peak is None:
        ideal_rd_peak, ideal_range_peak = _ideal_reference_peaks(config)
        reference_peak = ideal_rd_peak if reference_peak is None else reference_peak
        range_reference_peak = ideal_range_peak if range_reference_peak is None else range_reference_peak
    metrics = _metrics(
        scenario,
        config,
        target_echo,
        jammer,
        noise,
        processed,
        reference_peak,
    )
    return SimulationResult(
        scenario=scenario,
        target_echo=target_echo,
        jammer=jammer,
        noise=noise,
        received=received,
        processing=processed,
        metrics=metrics,
        reference_peak=reference_peak,
        range_reference_peak=range_reference_peak,
    )


def write_metrics(result: SimulationResult, output_dir: str | Path) -> Path:
    scenario_dir = Path(output_dir) / result.scenario
    scenario_dir.mkdir(parents=True, exist_ok=True)
    path = scenario_dir / "metrics.json"
    with path.open("w", encoding="utf-8") as stream:
        json.dump(asdict(result.metrics), stream, ensure_ascii=False, indent=2)
    return path


def write_summary(results: list[SimulationResult], output_dir: str | Path) -> Path:
    path = Path(output_dir) / "summary.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = [asdict(result.metrics) for result in results]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_scenarios(config: SimulationConfig, scenarios: list[str]) -> list[SimulationResult]:
    reference_peak, range_reference_peak = _ideal_reference_peaks(config)
    return [
        run_scenario(config, scenario, reference_peak, range_reference_peak)
        for scenario in scenarios
    ]
