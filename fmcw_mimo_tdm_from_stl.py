from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fmcw_mimo_tdm_common import (
    FmcwMimoTdmConfig,
    default_output_prefix,
    save_mimo_figure,
    simulate_mimo_tdm_scene,
)
from mimo_metrics import summarize_mimo_scene
from radar_common import C, next_power_of_two
from stl_scatterers import build_scatterer_cloud, load_stl


def build_parser(
    default_tx_count: int,
    default_rx_count: int,
    description: str,
    fixed_counts: bool,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("input_stl", type=Path, help="Path to the STL model.")
    parser.add_argument("--carrier-ghz", type=float, default=10.0, help="Carrier frequency in GHz.")
    parser.add_argument("--bandwidth-mhz", type=float, default=800.0, help="Bandwidth in MHz.")
    parser.add_argument("--chirp-duration-us", type=float, default=100.0, help="Chirp duration in microseconds.")
    parser.add_argument("--sample-rate-mhz", type=float, default=160.0, help="Fast-time ADC sample rate in MHz.")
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
        help="Overall pulse repetition frequency before TDM splitting.",
    )
    parser.add_argument(
        "--pulses-per-tx",
        type=int,
        default=64,
        help="Number of slow-time samples per transmitter after TDM separation.",
    )
    parser.add_argument(
        "--angle-span-deg",
        type=float,
        default=10.0,
        help="Total aspect angle span across the full TDM burst.",
    )
    parser.add_argument("--stand-off-m", type=float, default=1200.0, help="Radar-to-target center distance.")
    parser.add_argument("--scatterer-spacing-m", type=float, default=0.25, help="Scatterer sampling spacing.")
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
    parser.add_argument("--tx-spacing-m", type=float, default=0.60, help="Spacing between transmitters.")
    parser.add_argument("--rx-spacing-m", type=float, default=0.60, help="Spacing between receivers.")
    parser.add_argument("--range-window", choices=["none", "hann", "hamming", "blackman"], default="hann", help="Window applied to beat signal before range FFT.")
    if not fixed_counts:
        parser.add_argument("--tx-count", type=int, default=default_tx_count, help="Number of transmitters.")
        parser.add_argument("--rx-count", type=int, default=default_rx_count, help="Number of receivers.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed used for surface sampling.")
    parser.add_argument("--output-prefix", type=Path, default=None, help="Prefix for output files.")
    return parser


def resolve_channel_counts(
    args: argparse.Namespace,
    default_tx_count: int,
    default_rx_count: int,
    fixed_counts: bool,
) -> tuple[int, int]:
    tx_count = default_tx_count if fixed_counts else int(args.tx_count)
    rx_count = default_rx_count if fixed_counts else int(args.rx_count)
    if tx_count <= 0 or rx_count <= 0:
        raise ValueError("tx_count and rx_count must be positive.")
    return tx_count, rx_count


def build_config(
    args: argparse.Namespace,
    tx_count: int,
    rx_count: int,
) -> FmcwMimoTdmConfig:
    sample_count = int(round((args.chirp_duration_us * 1e-6) * (args.sample_rate_mhz * 1e6)))
    range_fft_size = args.range_fft_size or next_power_of_two(sample_count)
    if range_fft_size < sample_count:
        raise ValueError("range_fft_size must be at least the chirp sample count.")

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
        tx_spacing_m=args.tx_spacing_m,
        rx_spacing_m=args.rx_spacing_m,
        tx_count=tx_count,
        rx_count=rx_count,
        range_window=args.range_window,
    )


def save_scene_outputs(
    output_prefix: Path,
    input_label: str,
    cloud_points: np.ndarray,
    cloud_normals: np.ndarray,
    cloud_area_weights: np.ndarray,
    config: FmcwMimoTdmConfig,
    results: dict[str, np.ndarray | float],
    image_metrics: dict[str, float | int],
) -> None:
    np.savez_compressed(
        output_prefix.with_suffix(".npz"),
        fast_time_s=np.asarray(results["fast_time_s"]),
        reference_chirp=np.asarray(results["reference_chirp"], dtype=np.complex64),
        beat_signals=np.asarray(results["beat_signals"], dtype=np.complex64),
        range_profiles=np.asarray(results["range_profiles"], dtype=np.complex64),
        range_axis_m=np.asarray(results["range_axis_m"]),
        cross_range_axis_m=np.asarray(results["cross_range_axis_m"]),
        channel_image_db=np.asarray(results["channel_image_db"], dtype=np.float32),
        total_angles_rad=np.asarray(results["total_angles_rad"]),
        angles_per_tx_rad=np.asarray(results["angles_per_tx_rad"]),
        active_tx_per_pulse=np.asarray(results["active_tx_per_pulse"]),
        tx_positions_m=np.asarray(results["tx_positions_m"]),
        rx_positions_m=np.asarray(results["rx_positions_m"]),
        virtual_positions_m=np.asarray(results["virtual_positions_m"]),
        scatterer_points=cloud_points,
        scatterer_normals=cloud_normals,
        scatterer_area_weights=cloud_area_weights,
    )

    metadata = {
        "input_stl": input_label,
        "carrier_hz": config.carrier_hz,
        "bandwidth_hz": config.bandwidth_hz,
        "chirp_duration_s": config.chirp_duration_s,
        "sample_rate_hz": config.sample_rate_hz,
        "range_fft_size": config.range_fft_size,
        "prf_hz": config.prf_hz,
        "effective_prf_per_tx_hz": float(results["effective_prf_per_tx_hz"]),
        "tx_count": config.tx_count,
        "rx_count": config.rx_count,
        "pulses_per_tx": config.pulses_per_tx,
        "total_pulses": int(config.pulses_per_tx * config.tx_count),
        "angle_span_deg": config.angle_span_deg,
        "stand_off_m": config.stand_off_m,
        "scatterer_spacing_m": config.scatterer_spacing_m,
        "radar_axis": config.radar_axis,
        "rotation_axis": config.rotation_axis,
        "array_axis": config.array_axis,
        "tx_spacing_m": config.tx_spacing_m,
        "rx_spacing_m": config.rx_spacing_m,
        "tx_positions_m": np.asarray(results["tx_positions_m"]).tolist(),
        "rx_positions_m": np.asarray(results["rx_positions_m"]).tolist(),
        "virtual_positions_m": np.asarray(results["virtual_positions_m"]).tolist(),
        "wavelength_m": float(results["wavelength_m"]),
        "chirp_slope_hz_per_s": float(results["chirp_slope_hz_per_s"]),
        "range_resolution_m": C / (2.0 * config.bandwidth_hz),
        "range_bin_spacing_m": float(results["range_bin_spacing_m"]),
        "fast_time_sample_count": int(np.asarray(results["fast_time_s"]).size),
        "scatterer_count": int(cloud_points.shape[0]),
        "image_metrics": image_metrics,
        "channel_layout": "[tx_index, rx_index, pulse_index, range_bin]",
        "simulation_backend": "frequency-domain synthesis of deramped beat spectrum with TDM-separated transmitters",
    }
    output_prefix.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main(
    default_tx_count: int = 4,
    default_rx_count: int = 4,
    default_suffix: str | None = None,
    description: str = "Create a generic Ntx x Nrx TDM FMCW MIMO-ISAR image directly from an STL file.",
    fixed_counts: bool = False,
) -> None:
    parser = build_parser(default_tx_count, default_rx_count, description, fixed_counts)
    args = parser.parse_args()

    tx_count, rx_count = resolve_channel_counts(args, default_tx_count, default_rx_count, fixed_counts)
    input_path = args.input_stl.resolve()
    triangles = load_stl(input_path)
    cloud = build_scatterer_cloud(
        triangles=triangles,
        spacing_m=args.scatterer_spacing_m,
        seed=args.seed,
        center_model=True,
    )
    config = build_config(args, tx_count, rx_count)
    results = simulate_mimo_tdm_scene(cloud.points, cloud.normals, cloud.area_weights, config)
    image_metrics = summarize_mimo_scene(results, config, scatterer_count=cloud.points.shape[0])

    output_suffix = default_suffix or f"mimo_{tx_count}x{rx_count}_tdm"
    output_prefix = args.output_prefix or default_output_prefix(input_path.stem, output_suffix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    save_scene_outputs(
        output_prefix,
        str(input_path),
        cloud.points,
        cloud.normals,
        cloud.area_weights,
        config,
        results,
        image_metrics,
    )
    save_mimo_figure(
        output_prefix.with_suffix(".png"),
        cloud.points,
        np.asarray(results["channel_image_db"]),
        np.asarray(results["channel_image"]),
        np.asarray(results["range_axis_m"]),
        np.asarray(results["cross_range_axis_m"]),
        np.asarray(results["tx_positions_m"]),
        np.asarray(results["rx_positions_m"]),
        np.asarray(results["virtual_positions_m"]),
        config,
        figure_title=f"FMCW MIMO {tx_count}x{rx_count} TDM ISAR channels",
    )

    print(f"input: {input_path}")
    print(f"scatterers: {cloud.points.shape[0]}")
    print(f"carrier_ghz: {config.carrier_hz / 1e9:.3f}")
    print(f"bandwidth_mhz: {config.bandwidth_hz / 1e6:.3f}")
    print(f"chirp_duration_us: {config.chirp_duration_s * 1e6:.3f}")
    print(f"sample_rate_mhz: {config.sample_rate_hz / 1e6:.3f}")
    print(f"range_fft_size: {config.range_fft_size}")
    print(f"effective_prf_per_tx_hz: {float(results['effective_prf_per_tx_hz']):.3f}")
    print(f"tx_count: {config.tx_count}")
    print(f"rx_count: {config.rx_count}")
    print(f"pulses_per_tx: {config.pulses_per_tx}")
    print(f"virtual_aperture_span_m: {float(image_metrics['virtual_aperture_span_m']):.4f}")
    print(f"range_mainlobe_3db_m: {float(image_metrics['range_mainlobe_3db_m']):.4f}")
    print(f"cross_range_mainlobe_3db_m: {float(image_metrics['cross_range_mainlobe_3db_m']):.4f}")
    print(f"pslr_db: {float(image_metrics['pslr_db']):.3f}")
    print(f"contrast_db: {float(image_metrics['contrast_db']):.3f}")
    print(f"tx_positions_m: {np.asarray(results['tx_positions_m']).tolist()}")
    print(f"rx_positions_m: {np.asarray(results['rx_positions_m']).tolist()}")
    print(f"saved_npz: {output_prefix.with_suffix('.npz')}")
    print(f"saved_png: {output_prefix.with_suffix('.png')}")
    print(f"saved_json: {output_prefix.with_suffix('.json')}")


if __name__ == "__main__":
    main()