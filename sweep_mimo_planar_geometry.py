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
from fmcw_mimo_tdm_common import (
    FmcwMimoTdmConfig,
    save_mimo_figure,
    simulate_mimo_tdm_scene_with_positions,
)
from mimo_metrics import summarize_mimo_scene
from radar_common import axis_vector, monostatic_radar_position, next_power_of_two
from stl_scatterers import build_scatterer_cloud, load_stl


GRID_PRESETS: dict[str, dict[str, str]] = {
    "smoke": {
        "tx_grid_sizes": "1x1,2x1",
        "rx_grid_sizes": "1x1,2x1",
        "grid_spacings_m": "0.30",
    },
    "seminar": {
        "tx_grid_sizes": "1x1,2x1,2x2,3x2,4x1",
        "rx_grid_sizes": "1x1,2x1,2x2,3x2,4x1",
        "grid_spacings_m": "0.15,0.30,0.45",
    },
    "dense": {
        "tx_grid_sizes": "1x1,2x1,2x2,3x2,3x3,4x1,4x2",
        "rx_grid_sizes": "1x1,2x1,2x2,3x2,3x3,4x1,4x2",
        "grid_spacings_m": "0.10,0.20,0.30,0.45",
    },
}


def parse_grid_sizes(raw_value: str, label: str) -> list[tuple[int, int]]:
    """Parse comma-separated RxC grid size strings like '2x2,3x2,4x1'."""
    sizes: list[tuple[int, int]] = []
    for item in raw_value.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.lower().split("x")
        if len(parts) != 2:
            raise ValueError(f"{label}: expected RxC format, got '{item}'")
        rows, cols = int(parts[0]), int(parts[1])
        if rows <= 0 or cols <= 0:
            raise ValueError(f"{label}: grid dimensions must be positive, got '{item}'")
        pair = (rows, cols)
        if pair not in sizes:
            sizes.append(pair)
    if not sizes:
        raise ValueError(f"{label} must contain at least one grid size.")
    return sizes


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
    tx_rows: int, tx_cols: int,
    rx_rows: int, rx_cols: int,
    spacing_m: float,
    array_axis_1: str, array_axis_2: str,
) -> str:
    return (
        f"tx{tx_rows}x{tx_cols}_rx{rx_rows}x{rx_cols}"
        f"_sp{slugify_float(spacing_m)}"
        f"_{array_axis_1}{array_axis_2}"
    )


def planar_grid_positions(
    center: np.ndarray,
    rows: int,
    cols: int,
    spacing_m: float,
    axis_1_name: str,
    axis_2_name: str,
) -> np.ndarray:
    """Generate element positions on a 2D rectangular grid.

    axis_1 is the column direction, axis_2 is the row direction.
    Returns shape [rows*cols, 3].
    """
    axis_1 = axis_vector(axis_1_name)
    axis_2 = axis_vector(axis_2_name)
    col_offsets = (np.arange(cols, dtype=np.float64) - 0.5 * (cols - 1)) * spacing_m
    row_offsets = (np.arange(rows, dtype=np.float64) - 0.5 * (rows - 1)) * spacing_m
    positions = np.zeros((rows * cols, 3), dtype=np.float64)
    idx = 0
    for r_off in row_offsets:
        for c_off in col_offsets:
            positions[idx] = center + c_off * axis_1 + r_off * axis_2
            idx += 1
    return positions


def nominal_spacing_m(positions: np.ndarray, axis_name: str) -> float:
    """Minimum nonzero spacing along a given axis."""
    offsets = positions @ axis_vector(axis_name)
    unique = np.unique(np.round(offsets, decimals=9))
    if unique.size < 2:
        return 0.0
    diffs = np.diff(unique)
    diffs = diffs[np.abs(diffs) > 1e-9]
    return float(np.min(np.abs(diffs))) if diffs.size > 0 else 0.0


def default_output_dir(input_path: Path, preset: str) -> Path:
    script_dir = Path(__file__).resolve().parent
    generated_dir = script_dir.parent / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = input_path.stem.replace(" ", "_").replace(".", "_").lower()
    suffix = f"_planar_sweep_{preset}" if preset != "custom" else "_planar_sweep"
    return generated_dir / f"{safe_stem}{suffix}"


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


def build_config(
    args: argparse.Namespace,
    range_fft_size: int,
    tx_positions: np.ndarray,
    rx_positions: np.ndarray,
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
        array_axis=args.array_axis_1,
        tx_spacing_m=nominal_spacing_m(tx_positions, args.array_axis_1),
        rx_spacing_m=nominal_spacing_m(rx_positions, args.array_axis_1),
        tx_count=int(tx_positions.shape[0]),
        rx_count=int(rx_positions.shape[0]),
    )


def save_case_artifacts(
    case_prefix: Path,
    input_path: Path,
    cloud: object,
    config: FmcwMimoTdmConfig,
    results: dict[str, np.ndarray | float],
    metrics: dict[str, float | int],
    tx_grid: tuple[int, int],
    rx_grid: tuple[int, int],
    spacing_m: float,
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
        figure_title=f"Planar sweep {case_prefix.stem}",
    )
    payload = {
        "input_stl": str(input_path),
        "config": asdict(config),
        "tx_grid": list(tx_grid),
        "rx_grid": list(rx_grid),
        "spacing_m": spacing_m,
        "metrics": metrics,
    }
    case_prefix.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a planar (2D grid) geometry sweep on the NxM TDM backend and export CSV/JSON metrics.",
    )
    parser.add_argument("input_stl", type=Path, help="Path to the STL model.")
    parser.add_argument("--carrier-ghz", type=float, default=10.0)
    parser.add_argument("--bandwidth-mhz", type=float, default=600.0)
    parser.add_argument("--chirp-duration-us", type=float, default=100.0)
    parser.add_argument("--sample-rate-mhz", type=float, default=120.0)
    parser.add_argument("--range-fft-size", type=int, default=None)
    parser.add_argument("--prf-hz", type=float, default=1200.0)
    parser.add_argument("--pulses-per-tx", type=int, default=24)
    parser.add_argument("--angle-span-deg", type=float, default=8.0)
    parser.add_argument("--stand-off-m", type=float, default=1200.0)
    parser.add_argument("--scatterer-spacing-m", type=float, default=0.80)
    parser.add_argument("--dynamic-range-db", type=float, default=35.0)
    parser.add_argument("--radar-axis", choices=["x", "y", "z"], default="x")
    parser.add_argument("--rotation-axis", choices=["x", "y", "z"], default="y")
    parser.add_argument(
        "--array-axis-1", choices=["x", "y", "z"], default="z",
        help="Primary array axis (columns of the planar grid).",
    )
    parser.add_argument(
        "--array-axis-2", choices=["x", "y", "z"], default="y",
        help="Secondary array axis (rows of the planar grid).",
    )
    parser.add_argument(
        "--grid-preset", choices=["custom", *GRID_PRESETS.keys()], default="custom",
        help="Convenience preset for sweep size.",
    )
    parser.add_argument(
        "--tx-grid-sizes", type=str, default="2x1,2x2",
        help="Comma-separated Tx grid sizes as RxC (e.g. '2x2,3x2').",
    )
    parser.add_argument(
        "--rx-grid-sizes", type=str, default="2x1,2x2",
        help="Comma-separated Rx grid sizes as RxC.",
    )
    parser.add_argument(
        "--grid-spacings-m", type=str, default="0.15,0.30,0.45",
        help="Comma-separated element spacings (same in both axes).",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--save-case-artifacts", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--skip-analysis", action="store_true")
    return parser.parse_args()


def resolve_grid_lists(args: argparse.Namespace):
    if args.grid_preset != "custom":
        preset = GRID_PRESETS[args.grid_preset]
        return (
            parse_grid_sizes(preset["tx_grid_sizes"], "tx-grid-sizes"),
            parse_grid_sizes(preset["rx_grid_sizes"], "rx-grid-sizes"),
            parse_float_list(preset["grid_spacings_m"], "grid-spacings-m"),
        )
    return (
        parse_grid_sizes(args.tx_grid_sizes, "tx-grid-sizes"),
        parse_grid_sizes(args.rx_grid_sizes, "rx-grid-sizes"),
        parse_float_list(args.grid_spacings_m, "grid-spacings-m"),
    )


def build_combinations(
    tx_grids: list[tuple[int, int]],
    rx_grids: list[tuple[int, int]],
    spacings: list[float],
) -> list[tuple[tuple[int, int], tuple[int, int], float]]:
    combos: list[tuple[tuple[int, int], tuple[int, int], float]] = []
    for tx_grid, rx_grid, spacing in product(tx_grids, rx_grids, spacings):
        tx_total = tx_grid[0] * tx_grid[1]
        rx_total = rx_grid[0] * rx_grid[1]
        # 1-element grids only need one spacing value
        if tx_total == 1 and rx_total == 1 and spacing != spacings[0]:
            continue
        combos.append((tx_grid, rx_grid, spacing))
    return combos


def main() -> None:
    args = parse_args()
    if args.array_axis_1 == args.array_axis_2:
        raise ValueError("array-axis-1 and array-axis-2 must be different.")

    tx_grids, rx_grids, spacings = resolve_grid_lists(args)
    input_path = args.input_stl.resolve()
    output_dir = (args.output_dir or default_output_dir(input_path, args.grid_preset)).resolve()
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

    radar_center = monostatic_radar_position(args.stand_off_m, args.radar_axis)
    rows_list: list[dict[str, object]] = []
    sweep_started = time.perf_counter()
    combinations = build_combinations(tx_grids, rx_grids, spacings)

    for tx_grid, rx_grid, spacing_m in combinations:
        tx_rows, tx_cols = tx_grid
        rx_rows, rx_cols = rx_grid
        name = case_name(tx_rows, tx_cols, rx_rows, rx_cols, spacing_m, args.array_axis_1, args.array_axis_2)

        tx_positions = planar_grid_positions(
            radar_center, tx_rows, tx_cols, spacing_m, args.array_axis_1, args.array_axis_2,
        )
        rx_positions = planar_grid_positions(
            radar_center, rx_rows, rx_cols, spacing_m, args.array_axis_1, args.array_axis_2,
        )

        config = build_config(args, range_fft_size, tx_positions, rx_positions)

        row: dict[str, object] = {
            "case_name": name,
            "geometry_family": "planar",
            "tx_grid": f"{tx_rows}x{tx_cols}",
            "rx_grid": f"{rx_rows}x{rx_cols}",
            "tx_count": tx_rows * tx_cols,
            "rx_count": rx_rows * rx_cols,
            "grid_spacing_m": spacing_m,
            "array_axis_1": args.array_axis_1,
            "array_axis_2": args.array_axis_2,
            "status": "ok",
            "error": "",
        }
        case_started = time.perf_counter()

        try:
            results = simulate_mimo_tdm_scene_with_positions(
                cloud.points, cloud.normals, cloud.area_weights,
                tx_positions, rx_positions, config,
            )
            metrics = summarize_mimo_scene(results, config, scatterer_count=cloud.points.shape[0])
            row.update(metrics)

            if args.save_case_artifacts:
                case_prefix = cases_dir / name
                save_case_artifacts(
                    case_prefix, input_path, cloud, config, results, metrics,
                    tx_grid, rx_grid, spacing_m,
                )
                row["artifact_prefix"] = str(case_prefix)

            print(
                f"ok: {name} | "
                f"aperture={float(metrics['virtual_aperture_span_m']):.3f} m | "
                f"fill={float(metrics['virtual_fill_factor']):.3f} | "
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
            rows_list.append(row)

    summary = {
        "input_stl": str(input_path),
        "output_dir": str(output_dir),
        "geometry_family": "planar",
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
        "array_axis_1": args.array_axis_1,
        "array_axis_2": args.array_axis_2,
        "tx_grids": [f"{r}x{c}" for r, c in tx_grids],
        "rx_grids": [f"{r}x{c}" for r, c in rx_grids],
        "grid_spacings_m": spacings,
        "scatterer_count": int(cloud.points.shape[0]),
        "case_count": len(rows_list),
        "successful_case_count": sum(r["status"] == "ok" for r in rows_list),
        "failed_case_count": sum(r["status"] != "ok" for r in rows_list),
        "duration_s": round(time.perf_counter() - sweep_started, 3),
        "cases": rows_list,
    }

    summary_json_path = output_dir / "summary.json"
    summary_csv_path = output_dir / "summary.csv"
    summary_json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_summary_csv(summary_csv_path, rows_list)

    if not args.skip_analysis:
        analysis_outputs = analyze_summary_csv(
            [summary_csv_path],
            output_dir=output_dir,
            title=f"Planar sweep | {input_path.stem}",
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
