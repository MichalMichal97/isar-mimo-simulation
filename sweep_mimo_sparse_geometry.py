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


def _centered_units(values: list[float]) -> np.ndarray:
    offsets = np.asarray(values, dtype=np.float64)
    return offsets - float(np.mean(offsets))


SPARSE_LAYOUT_LIBRARY: dict[str, np.ndarray] = {
    "uniform4": _centered_units([0.0, 1.0, 2.0, 3.0]),
    "edge_sparse4": _centered_units([0.0, 2.0, 3.0, 5.0]),
    "golomb4": _centered_units([0.0, 1.0, 4.0, 6.0]),
    "uniform6": _centered_units([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]),
    "golomb6": _centered_units([0.0, 1.0, 4.0, 10.0, 12.0, 17.0]),
}


def parse_float_list(raw_value: str, label: str) -> list[float]:
    values = [float(item.strip()) for item in raw_value.split(",") if item.strip()]
    if not values:
        raise ValueError(f"{label} must contain at least one value.")
    if any(value < 0.0 for value in values):
        raise ValueError(f"{label} must contain only non-negative floats.")
    return list(dict.fromkeys(values))


def parse_layout_list(raw_value: str, label: str) -> list[str]:
    values = [item.strip() for item in raw_value.split(",") if item.strip()]
    if not values:
        raise ValueError(f"{label} must contain at least one layout name.")
    unknown = [value for value in values if value not in SPARSE_LAYOUT_LIBRARY]
    if unknown:
        raise ValueError(f"Unknown layouts in {label}: {', '.join(unknown)}")
    return list(dict.fromkeys(values))


def slugify_float(value: float) -> str:
    return f"{value:.3f}".replace("-", "m").replace(".", "p")


def default_output_dir(input_path: Path) -> Path:
    script_dir = Path(__file__).resolve().parent
    generated_dir = script_dir.parent / "generated"
    generated_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = input_path.stem.replace(" ", "_").replace(".", "_").lower()
    return generated_dir / f"{safe_stem}_sparse_geometry_sweep"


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


def case_name(
    tx_layout_name: str,
    rx_layout_name: str,
    tx_base_spacing_m: float,
    rx_base_spacing_m: float,
    array_axis: str,
) -> str:
    return (
        f"tx_{tx_layout_name}_{slugify_float(tx_base_spacing_m)}"
        f"_rx_{rx_layout_name}_{slugify_float(rx_base_spacing_m)}"
        f"_{array_axis}"
    )


def scaled_offsets(layout_name: str, base_spacing_m: float) -> np.ndarray:
    return SPARSE_LAYOUT_LIBRARY[layout_name] * base_spacing_m


def nominal_spacing_m(offsets: np.ndarray) -> float:
    if offsets.size < 2:
        return 0.0
    diffs = np.diff(np.sort(offsets.astype(np.float64)))
    diffs = diffs[np.abs(diffs) > 1e-9]
    if diffs.size == 0:
        return 0.0
    return float(np.min(np.abs(diffs)))


def positions_from_offsets(
    stand_off_m: float,
    radar_axis: str,
    array_axis: str,
    offsets: np.ndarray,
) -> np.ndarray:
    radar_center = monostatic_radar_position(stand_off_m, radar_axis)
    return radar_center[None, :] + offsets[:, None] * axis_vector(array_axis)[None, :]


def build_config(
    args: argparse.Namespace,
    range_fft_size: int,
    tx_offsets: np.ndarray,
    rx_offsets: np.ndarray,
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
        tx_spacing_m=nominal_spacing_m(tx_offsets),
        rx_spacing_m=nominal_spacing_m(rx_offsets),
        tx_count=int(tx_offsets.size),
        rx_count=int(rx_offsets.size),
    )


def save_case_artifacts(
    case_prefix: Path,
    input_path: Path,
    cloud: object,
    config: FmcwMimoTdmConfig,
    results: dict[str, np.ndarray | float],
    metrics: dict[str, float | int],
    tx_layout_name: str,
    rx_layout_name: str,
    tx_offsets: np.ndarray,
    rx_offsets: np.ndarray,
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
        figure_title=f"Sparse sweep case {case_prefix.stem}",
    )

    payload = {
        "input_stl": str(input_path),
        "config": asdict(config),
        "tx_layout_name": tx_layout_name,
        "rx_layout_name": rx_layout_name,
        "tx_offsets_m": tx_offsets.tolist(),
        "rx_offsets_m": rx_offsets.tolist(),
        "metrics": metrics,
    }
    case_prefix.with_suffix(".json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a sparse linear geometry sweep on the NxM TDM backend and export CSV/JSON metrics.",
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
    parser.add_argument("--prf-hz", type=float, default=1200.0, help="Overall PRF before TDM splitting.")
    parser.add_argument("--pulses-per-tx", type=int, default=24, help="Number of slow-time samples per transmitter.")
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
        help="Axis along which sparse linear arrays are laid out.",
    )
    parser.add_argument(
        "--tx-layouts",
        type=str,
        default="uniform4,edge_sparse4,golomb4,uniform6,golomb6",
        help="Comma-separated sparse Tx layout names.",
    )
    parser.add_argument(
        "--rx-layouts",
        type=str,
        default="uniform4,edge_sparse4,golomb4,uniform6,golomb6",
        help="Comma-separated sparse Rx layout names.",
    )
    parser.add_argument(
        "--tx-base-spacings-m",
        type=str,
        default="0.15,0.30,0.45",
        help="Comma-separated scale factors for Tx layout units.",
    )
    parser.add_argument(
        "--rx-base-spacings-m",
        type=str,
        default="0.15,0.30,0.45",
        help="Comma-separated scale factors for Rx layout units.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed used for surface sampling.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for sweep outputs. Default: generated/<model>_sparse_geometry_sweep",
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


def main() -> None:
    args = parse_args()
    tx_layouts = parse_layout_list(args.tx_layouts, "tx-layouts")
    rx_layouts = parse_layout_list(args.rx_layouts, "rx-layouts")
    tx_base_spacings = parse_float_list(args.tx_base_spacings_m, "tx-base-spacings-m")
    rx_base_spacings = parse_float_list(args.rx_base_spacings_m, "rx-base-spacings-m")

    input_path = args.input_stl.resolve()
    output_dir = (args.output_dir or default_output_dir(input_path)).resolve()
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
    combinations = list(product(tx_layouts, rx_layouts, tx_base_spacings, rx_base_spacings))

    for tx_layout_name, rx_layout_name, tx_base_spacing_m, rx_base_spacing_m in combinations:
        tx_offsets = scaled_offsets(tx_layout_name, tx_base_spacing_m)
        rx_offsets = scaled_offsets(rx_layout_name, rx_base_spacing_m)
        tx_positions = positions_from_offsets(args.stand_off_m, args.radar_axis, args.array_axis, tx_offsets)
        rx_positions = positions_from_offsets(args.stand_off_m, args.radar_axis, args.array_axis, rx_offsets)
        config = build_config(args, range_fft_size, tx_offsets, rx_offsets)

        name = case_name(tx_layout_name, rx_layout_name, tx_base_spacing_m, rx_base_spacing_m, args.array_axis)
        row: dict[str, object] = {
            "case_name": name,
            "geometry_family": "sparse_linear",
            "tx_layout_name": tx_layout_name,
            "rx_layout_name": rx_layout_name,
            "tx_base_spacing_m": tx_base_spacing_m,
            "rx_base_spacing_m": rx_base_spacing_m,
            "status": "ok",
            "error": "",
            "array_axis": args.array_axis,
        }
        case_started = time.perf_counter()

        try:
            results = simulate_mimo_tdm_scene_with_positions(
                cloud.points,
                cloud.normals,
                cloud.area_weights,
                tx_positions,
                rx_positions,
                config,
            )
            metrics = summarize_mimo_scene(results, config, scatterer_count=cloud.points.shape[0])
            row.update(metrics)

            if args.save_case_artifacts:
                case_prefix = cases_dir / name
                save_case_artifacts(
                    case_prefix,
                    input_path,
                    cloud,
                    config,
                    results,
                    metrics,
                    tx_layout_name,
                    rx_layout_name,
                    tx_offsets,
                    rx_offsets,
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
            rows.append(row)

    summary = {
        "input_stl": str(input_path),
        "output_dir": str(output_dir),
        "geometry_family": "sparse_linear",
        "layout_library_units": {key: value.tolist() for key, value in SPARSE_LAYOUT_LIBRARY.items()},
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
        "tx_layouts": tx_layouts,
        "rx_layouts": rx_layouts,
        "tx_base_spacings_m": tx_base_spacings,
        "rx_base_spacings_m": rx_base_spacings,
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
            title=f"Sparse linear sweep | {input_path.stem}",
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