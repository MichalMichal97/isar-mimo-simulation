from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from analyze_sweep_summary import analyze_summary_csv
from fmcw_mimo_tdm_common import FmcwMimoTdmConfig, save_mimo_figure, simulate_mimo_tdm_scene
from mimo_metrics import summarize_mimo_scene
from radar_common import next_power_of_two
from stl_scatterers import build_scatterer_cloud, load_stl


GRID_PRESETS: dict[str, dict[str, str]] = {
    "smoke": {
        "tx_counts": "1,2",
        "rx_counts": "1,2",
        "tx_spacings_m": "0.30",
        "rx_spacings_m": "0.30",
    },
    "seminar": {
        "tx_counts": "1,2,4,6",
        "rx_counts": "1,2,4,6",
        "tx_spacings_m": "0.15,0.30,0.45,0.60",
        "rx_spacings_m": "0.15,0.30,0.45,0.60",
    },
    "dense": {
        "tx_counts": "1,2,4,6,8",
        "rx_counts": "1,2,4,6,8",
        "tx_spacings_m": "0.10,0.20,0.30,0.45,0.60",
        "rx_spacings_m": "0.10,0.20,0.30,0.45,0.60",
    },
}


def parse_int_list(raw_value: str, label: str) -> list[int]:
    values = [int(item.strip()) for item in raw_value.split(",") if item.strip()]
    if not values:
        raise ValueError(f"{label} must contain at least one value.")
    if any(value <= 0 for value in values):
        raise ValueError(f"{label} must contain only positive integers.")
    return list(dict.fromkeys(values))


def parse_float_list(raw_value: str, label: str) -> list[float]:
    values = [float(item.strip()) for item in raw_value.split(",") if item.strip()]
    if not values:
        raise ValueError(f"{label} must contain at least one value.")
    if any(value < 0.0 for value in values):
        raise ValueError(f"{label} must contain only non-negative floats.")
    return list(dict.fromkeys(values))


def slugify_float(value: float) -> str:
    return f"{value:.3f}".replace("-", "m").replace(".", "p")


def case_name(
    tx_count: int,
    rx_count: int,
    tx_spacing_m: float,
    rx_spacing_m: float,
    array_axis: str,
) -> str:
    return (
        f"tx{tx_count}_rx{rx_count}"
        f"_txs{slugify_float(tx_spacing_m)}"
        f"_rxs{slugify_float(rx_spacing_m)}"
        f"_{array_axis}"
    )


def default_output_dir(input_path: Path) -> Path:
    script_dir = Path(__file__).resolve().parent
    generated_dir = script_dir.parent / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = input_path.stem.replace(" ", "_").replace(".", "_").lower()
    return generated_dir / f"{safe_stem}_geometry_sweep"


def default_output_dir_for_preset(input_path: Path, grid_preset: str) -> Path:
    if grid_preset == "custom":
        return default_output_dir(input_path)

    script_dir = Path(__file__).resolve().parent
    generated_dir = script_dir.parent / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = input_path.stem.replace(" ", "_").replace(".", "_").lower()
    return generated_dir / f"{safe_stem}_geometry_sweep_{grid_preset}"


def build_config(
    args: argparse.Namespace,
    range_fft_size: int,
    tx_count: int,
    rx_count: int,
    tx_spacing_m: float,
    rx_spacing_m: float,
) -> FmcwMimoTdmConfig:
    return FmcwMimoTdmConfig(
        carrier_hz=args.carrier_ghz * 1e9,
        bandwidth_hz=args.bandwidth_mhz * 1e6,
        chirp_duration_s=args.chirp_duration_us * 1e-6,
        sample_rate_hz=args.sample_rate_mhz * 1e6,
        range_fft_size=range_fft_size,
        prf_hz=args.prf_hz,
        pulses_per_tx=args.pulses_per_tx,
        angle_span_deg=args.angle_span_deg,
        stand_off_m=args.stand_off_m,
        scatterer_spacing_m=args.scatterer_spacing_m,
        dynamic_range_db=args.dynamic_range_db,
        radar_axis=args.radar_axis,
        rotation_axis=args.rotation_axis,
        array_axis=args.array_axis,
        tx_spacing_m=tx_spacing_m,
        rx_spacing_m=rx_spacing_m,
        tx_count=tx_count,
        rx_count=rx_count,
    )


def write_summary_csv(output_path: Path, rows: list[dict[str, object]]) -> None:
    field_names: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in field_names:
                field_names.append(key)

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_names)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_case_artifacts(
    case_prefix: Path,
    input_path: Path,
    cloud: object,
    config: FmcwMimoTdmConfig,
    results: dict[str, np.ndarray | float],
    metrics: dict[str, float | int],
) -> None:
    save_mimo_figure(
        case_prefix.with_suffix(".png"),
        cloud.points,
        np.asarray(results["channel_image_db"]),
        np.asarray(results["channel_image"]),
        np.asarray(results["range_axis_m"]),
        np.asarray(results["cross_range_axis_m"]),
        np.asarray(results["tx_positions_m"]),
        np.asarray(results["rx_positions_m"]),
        np.asarray(results["virtual_positions_m"]),
        config,
        figure_title=f"Sweep case {case_prefix.stem}",
    )

    payload = {
        "input_stl": str(input_path),
        "config": asdict(config),
        "metrics": metrics,
    }
    case_prefix.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the first automatic geometry sweep on the NxM TDM backend and export CSV/JSON metrics.",
    )
    parser.add_argument("input_stl", type=Path, help="Path to the STL model.")
    parser.add_argument("--carrier-ghz", type=float, default=10.0, help="Carrier frequency in GHz.")
    parser.add_argument("--bandwidth-mhz", type=float, default=600.0, help="Bandwidth in MHz.")
    parser.add_argument("--chirp-duration-us", type=float, default=100.0, help="Chirp duration in microseconds.")
    parser.add_argument("--sample-rate-mhz", type=float, default=120.0, help="Fast-time ADC sample rate in MHz.")
    parser.add_argument(
        "--range-fft-size",
        type=int,
        default=None,
        help="Range FFT size. Default: next power of two of the chirp sample count.",
    )
    parser.add_argument(
        "--prf-hz",
        type=float,
        default=1200.0,
        help="Overall PRF before TDM splitting.",
    )
    parser.add_argument(
        "--pulses-per-tx",
        type=int,
        default=24,
        help="Number of slow-time samples per transmitter.",
    )
    parser.add_argument("--angle-span-deg", type=float, default=8.0, help="Total aspect angle span.")
    parser.add_argument("--stand-off-m", type=float, default=1200.0, help="Radar-to-target center distance.")
    parser.add_argument(
        "--scatterer-spacing-m",
        type=float,
        default=0.80,
        help="Scatterer sampling spacing for the sweep run.",
    )
    parser.add_argument("--dynamic-range-db", type=float, default=35.0, help="Displayed image dynamic range.")
    parser.add_argument("--radar-axis", choices=["x", "y", "z"], default="x", help="Radar line-of-sight axis.")
    parser.add_argument(
        "--rotation-axis",
        choices=["x", "y", "z"],
        default="y",
        help="Synthetic aperture rotation axis.",
    )
    parser.add_argument(
        "--array-axis",
        choices=["x", "y", "z"],
        default="z",
        help="Axis along which Tx and Rx arrays are laid out.",
    )
    parser.add_argument(
        "--grid-preset",
        choices=["custom", *GRID_PRESETS.keys()],
        default="custom",
        help="Convenience preset for sweep size. Use custom to keep explicit CLI lists.",
    )
    parser.add_argument("--tx-counts", type=str, default="2,4", help="Comma-separated transmitter counts.")
    parser.add_argument("--rx-counts", type=str, default="2,4", help="Comma-separated receiver counts.")
    parser.add_argument(
        "--tx-spacings-m",
        type=str,
        default="0.30,0.45,0.60",
        help="Comma-separated transmitter spacings in meters.",
    )
    parser.add_argument(
        "--rx-spacings-m",
        type=str,
        default="0.30,0.45,0.60",
        help="Comma-separated receiver spacings in meters.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed used for surface sampling.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for sweep outputs. Default: generated/<model>_geometry_sweep",
    )
    parser.add_argument(
        "--save-case-artifacts",
        action="store_true",
        help="Save per-case PNG and JSON files in addition to summary CSV/JSON.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort the sweep on the first failed configuration.",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Skip ranking aggregation and overview plots after writing summary.csv.",
    )
    return parser.parse_args()


def resolve_grid_lists(args: argparse.Namespace) -> tuple[list[int], list[int], list[float], list[float]]:
    if args.grid_preset != "custom":
        preset = GRID_PRESETS[args.grid_preset]
        return (
            parse_int_list(preset["tx_counts"], "tx-counts"),
            parse_int_list(preset["rx_counts"], "rx-counts"),
            parse_float_list(preset["tx_spacings_m"], "tx-spacings-m"),
            parse_float_list(preset["rx_spacings_m"], "rx-spacings-m"),
        )

    return (
        parse_int_list(args.tx_counts, "tx-counts"),
        parse_int_list(args.rx_counts, "rx-counts"),
        parse_float_list(args.tx_spacings_m, "tx-spacings-m"),
        parse_float_list(args.rx_spacings_m, "rx-spacings-m"),
    )


def build_combinations(
    tx_counts: list[int],
    rx_counts: list[int],
    tx_spacings: list[float],
    rx_spacings: list[float],
) -> list[tuple[int, int, float, float]]:
    combinations: list[tuple[int, int, float, float]] = []
    for tx_count in tx_counts:
        effective_tx_spacings = tx_spacings[:1] if tx_count == 1 else tx_spacings
        for rx_count in rx_counts:
            effective_rx_spacings = rx_spacings[:1] if rx_count == 1 else rx_spacings
            combinations.extend(product([tx_count], [rx_count], effective_tx_spacings, effective_rx_spacings))
    return combinations


def main() -> None:
    args = parse_args()
    tx_counts, rx_counts, tx_spacings, rx_spacings = resolve_grid_lists(args)

    input_path = args.input_stl.resolve()
    output_dir = (args.output_dir or default_output_dir_for_preset(input_path, args.grid_preset)).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    cases_dir = output_dir / "cases"
    if args.save_case_artifacts:
        cases_dir.mkdir(parents=True, exist_ok=True)

    triangles = load_stl(input_path)
    cloud = build_scatterer_cloud(
        triangles=triangles,
        spacing_m=args.scatterer_spacing_m,
        seed=args.seed,
        center_model=True,
    )

    sample_count = int(round((args.chirp_duration_us * 1e-6) * (args.sample_rate_mhz * 1e6)))
    range_fft_size = args.range_fft_size or next_power_of_two(sample_count)
    if range_fft_size < sample_count:
        raise ValueError("range_fft_size must be at least the chirp sample count.")

    rows: list[dict[str, object]] = []
    sweep_started = time.perf_counter()
    combinations = build_combinations(tx_counts, rx_counts, tx_spacings, rx_spacings)

    for tx_count, rx_count, tx_spacing_m, rx_spacing_m in combinations:
        name = case_name(tx_count, rx_count, tx_spacing_m, rx_spacing_m, args.array_axis)
        row: dict[str, object] = {
            "case_name": name,
            "geometry_family": "linear_uniform",
            "tx_layout_name": f"uniform_{tx_count}",
            "rx_layout_name": f"uniform_{rx_count}",
            "status": "ok",
            "error": "",
            "tx_count": tx_count,
            "rx_count": rx_count,
            "tx_spacing_m": tx_spacing_m,
            "rx_spacing_m": rx_spacing_m,
            "array_axis": args.array_axis,
        }
        case_started = time.perf_counter()

        try:
            config = build_config(args, range_fft_size, tx_count, rx_count, tx_spacing_m, rx_spacing_m)
            results = simulate_mimo_tdm_scene(cloud.points, cloud.normals, cloud.area_weights, config)
            metrics = summarize_mimo_scene(results, config, scatterer_count=cloud.points.shape[0])
            row.update(metrics)

            if args.save_case_artifacts:
                case_prefix = cases_dir / name
                save_case_artifacts(case_prefix, input_path, cloud, config, results, metrics)
                row["artifact_prefix"] = str(case_prefix)

            print(
                f"ok: {name} | "
                f"aperture={float(metrics['virtual_aperture_span_m']):.3f} m | "
                f"cross_3db={float(metrics['cross_range_mainlobe_3db_m']):.3f} m | "
                f"pslr={float(metrics['pslr_db']):.2f} dB"
            )
        except Exception as error:
            row["status"] = "error"
            row["error"] = str(error)
            print(f"error: {name} | {error}")
            if args.fail_fast:
                raise
        finally:
            row["duration_s"] = round(time.perf_counter() - case_started, 3)
            rows.append(row)

    summary = {
        "input_stl": str(input_path),
        "output_dir": str(output_dir),
        "geometry_family": "linear_uniform",
        "grid_preset": args.grid_preset,
        "carrier_hz": args.carrier_ghz * 1e9,
        "bandwidth_hz": args.bandwidth_mhz * 1e6,
        "chirp_duration_s": args.chirp_duration_us * 1e-6,
        "sample_rate_hz": args.sample_rate_mhz * 1e6,
        "range_fft_size": range_fft_size,
        "prf_hz": args.prf_hz,
        "pulses_per_tx": args.pulses_per_tx,
        "angle_span_deg": args.angle_span_deg,
        "stand_off_m": args.stand_off_m,
        "scatterer_spacing_m": args.scatterer_spacing_m,
        "radar_axis": args.radar_axis,
        "rotation_axis": args.rotation_axis,
        "array_axis": args.array_axis,
        "tx_counts": tx_counts,
        "rx_counts": rx_counts,
        "tx_spacings_m": tx_spacings,
        "rx_spacings_m": rx_spacings,
        "scatterer_count": int(cloud.points.shape[0]),
        "case_count": len(rows),
        "successful_case_count": sum(row["status"] == "ok" for row in rows),
        "failed_case_count": sum(row["status"] != "ok" for row in rows),
        "duration_s": round(time.perf_counter() - sweep_started, 3),
        "cases": rows,
    }

    summary_json_path = output_dir / "summary.json"
    summary_csv_path = output_dir / "summary.csv"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_summary_csv(summary_csv_path, rows)

    if not args.skip_analysis:
        analysis_outputs = analyze_summary_csv(
            [summary_csv_path],
            output_dir=output_dir,
            title=f"Linear NxM sweep | {input_path.stem}",
        )
        summary["analysis_outputs"] = analysis_outputs
        summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"saved_ranking_table: {analysis_outputs['ranking_table_path']}")
        print(f"saved_rankings_json: {analysis_outputs['rankings_json_path']}")
        print(f"saved_overview_png: {analysis_outputs['overview_png_path']}")

    print(f"total_cases: {summary['case_count']}")
    print(f"successful_cases: {summary['successful_case_count']}")
    print(f"failed_cases: {summary['failed_case_count']}")
    print(f"saved_csv: {summary_csv_path}")
    print(f"saved_json: {summary_json_path}")


if __name__ == "__main__":
    main()