"""Command-line interface and PyCharm execution path."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import SCENARIOS, load_config
from .plotting import (
    close_all,
    save_diagnostics,
    save_range_doppler_2d,
    save_range_doppler_3d,
    save_range_doppler_zoom,
    show_all,
)
from .simulation import run_scenarios, write_metrics, write_summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LFM雷达六类干扰距离-多普勒仿真")
    parser.add_argument("--config", default="configs/default.yaml", help="YAML配置文件")
    parser.add_argument("--scenario", choices=("all", *SCENARIOS), default="all", help="运行场景")
    parser.add_argument(
        "--show",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="是否弹出Matplotlib图窗",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    show = config.plot.show if args.show is None else args.show
    scenarios = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
    print(f"配置文件：{Path(args.config).resolve()}")
    print(f"输出目录：{Path(config.output_dir).resolve()}")
    results = run_scenarios(config, scenarios)
    for result in results:
        image_path = save_diagnostics(result, config.radar, config.target, config.plot, config.output_dir)
        rd_2d_path = save_range_doppler_2d(result, config.target, config.plot, config.output_dir)
        rd_3d_path = save_range_doppler_3d(result, config.target, config.plot, config.output_dir)
        rd_zoom_path = None
        if result.scenario in {"cosine_phase", "isrj", "comb_spectrum"}:
            rd_zoom_path = save_range_doppler_zoom(
                result,
                config.target,
                config.plot,
                config.output_dir,
            )
        metrics_path = write_metrics(result, config.output_dir)
        metrics = result.metrics
        print(
            f"[{result.scenario}] 峰值距离={metrics.global_peak_range_m / 1e3:.3f} km, "
            f"峰值速度={metrics.global_peak_velocity_m_s:.2f} m/s, 图像={image_path}"
        )
        print(f"  二维距离-多普勒图：{rd_2d_path}")
        print(f"  三维距离-多普勒图：{rd_3d_path}")
        if rd_zoom_path is not None:
            print(f"  局部距离-多普勒图：{rd_zoom_path}")
        print(f"  指标：{metrics_path}")
        if not show:
            close_all()
    summary_path = write_summary(results, config.output_dir)
    print(f"汇总：{summary_path}")
    if show:
        show_all()
    else:
        close_all()
    return 0
