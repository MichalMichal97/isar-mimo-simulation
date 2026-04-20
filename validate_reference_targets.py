from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fmcw_mimo_tdm_common import FmcwMimoTdmConfig, simulate_mimo_tdm_scene
from fmcw_mono_isar_from_stl import FmcwRadarConfig, synthesize_deramped_profiles
from mimo_metrics import (
    axis_spacing,
    normalized_db,
    peak_location,
    strongest_peak_bins,
    threshold_extent,
)
from radar_common import C, crop_range_window, cross_range_axis, next_power_of_two, range_doppler_image
from reference_targets import SyntheticScattererCloud, build_reference_suite


def simulate_mono_case(target: SyntheticScattererCloud, config: FmcwRadarConfig) -> dict[str, np.ndarray | float]:
    (
        beat_signals,
        range_profiles,
        range_axis,
        angles,
        radar_position,
        chirp,
        fast_time,
        wavelength,
    ) = synthesize_deramped_profiles(
        target.points,
        target.normals,
        target.area_weights,
        config,
    )
    image = range_doppler_image(range_profiles)
    image_db = normalized_db(np.abs(image))
    cross_axis = cross_range_axis(config.prf_hz, config.pulse_count, config.angle_span_deg, wavelength)
    chirp_slope = config.bandwidth_hz / config.chirp_duration_s
    range_bin_spacing = C * config.sample_rate_hz / (2.0 * chirp_slope * config.range_fft_size)

    return {
        "fast_time_s": fast_time,
        "reference_chirp": chirp,
        "beat_signals": beat_signals,
        "range_profiles": range_profiles,
        "range_axis_m": range_axis,
        "cross_range_axis_m": cross_axis,
        "image": image,
        "image_db": image_db,
        "angles_rad": angles,
        "radar_position_m": radar_position,
        "wavelength_m": wavelength,
        "range_bin_spacing_m": range_bin_spacing,
    }


def evaluate_target(
    target: SyntheticScattererCloud,
    mono_config: FmcwRadarConfig,
    mimo_config: FmcwMimoTdmConfig,
) -> dict[str, object]:
    mono = simulate_mono_case(target, mono_config)
    mimo = simulate_mimo_tdm_scene(target.points, target.normals, target.area_weights, mimo_config)

    mono_range_axis = np.asarray(mono["range_axis_m"])
    mono_cross_axis = np.asarray(mono["cross_range_axis_m"])
    mono_image_db = np.asarray(mono["image_db"])
    mono_profiles = np.asarray(mono["range_profiles"])

    mimo_range_axis = np.asarray(mimo["range_axis_m"])
    mimo_cross_axis = np.asarray(mimo["cross_range_axis_m"])
    mimo_image_db = np.asarray(mimo["mimo_max_projection_db"])
    mimo_profiles = np.asarray(mimo["range_profiles"])

    mono_peak_range, mono_peak_cross = peak_location(mono_image_db, mono_range_axis, mono_cross_axis)
    mimo_peak_range, mimo_peak_cross = peak_location(mimo_image_db, mimo_range_axis, mimo_cross_axis)

    metrics: dict[str, float | int | bool | str] = {
        "mono_peak_range_m": mono_peak_range,
        "mono_peak_cross_range_m": mono_peak_cross,
        "mimo_peak_range_m": mimo_peak_range,
        "mimo_peak_cross_range_m": mimo_peak_cross,
        "mono_range_bin_spacing_m": float(mono["range_bin_spacing_m"]),
        "mimo_range_bin_spacing_m": float(mimo["range_bin_spacing_m"]),
        "mono_cross_bin_spacing_m": axis_spacing(mono_cross_axis),
        "mimo_cross_bin_spacing_m": axis_spacing(mimo_cross_axis),
    }

    if target.name == "point":
        range_tolerance = max(metrics["mono_range_bin_spacing_m"], metrics["mimo_range_bin_spacing_m"])
        cross_tolerance = max(metrics["mono_cross_bin_spacing_m"], metrics["mimo_cross_bin_spacing_m"], 0.15)
        metrics["mono_range_error_m"] = abs(mono_peak_range)
        metrics["mimo_range_error_m"] = abs(mimo_peak_range)
        metrics["mono_cross_error_m"] = abs(mono_peak_cross)
        metrics["mimo_cross_error_m"] = abs(mimo_peak_cross)
        metrics["status"] = bool(
            metrics["mono_range_error_m"] <= 1.5 * range_tolerance
            and metrics["mimo_range_error_m"] <= 1.5 * range_tolerance
            and metrics["mono_cross_error_m"] <= 1.5 * cross_tolerance
            and metrics["mimo_cross_error_m"] <= 1.5 * cross_tolerance
        )
        metrics["summary"] = (
            f"range_err_mono={metrics['mono_range_error_m']:.3f} m, "
            f"range_err_mimo={metrics['mimo_range_error_m']:.3f} m"
        )
    elif target.name == "two_points":
        mono_collapsed = np.max(np.abs(mono_profiles), axis=0)
        mimo_collapsed = np.max(np.abs(mimo_profiles), axis=(0, 1, 2))
        mono_peak_bins = strongest_peak_bins(mono_collapsed, peak_count=2, exclusion_bins=2)
        mimo_peak_bins = strongest_peak_bins(mimo_collapsed, peak_count=2, exclusion_bins=2)
        mono_separation = (
            abs(float(mono_range_axis[mono_peak_bins[1]] - mono_range_axis[mono_peak_bins[0]]))
            if len(mono_peak_bins) == 2
            else 0.0
        )
        mimo_separation = (
            abs(float(mimo_range_axis[mimo_peak_bins[1]] - mimo_range_axis[mimo_peak_bins[0]]))
            if len(mimo_peak_bins) == 2
            else 0.0
        )
        expected = float(target.expected_range_separation_m or 0.0)
        tolerance = 1.5 * max(metrics["mono_range_bin_spacing_m"], metrics["mimo_range_bin_spacing_m"])
        metrics["expected_separation_m"] = expected
        metrics["mono_measured_separation_m"] = mono_separation
        metrics["mimo_measured_separation_m"] = mimo_separation
        metrics["status"] = bool(
            len(mono_peak_bins) == 2
            and len(mimo_peak_bins) == 2
            and abs(mono_separation - expected) <= tolerance
            and abs(mimo_separation - expected) <= tolerance
        )
        metrics["summary"] = (
            f"expected={expected:.3f} m, mono={mono_separation:.3f} m, mimo={mimo_separation:.3f} m"
        )
    elif target.name == "dihedral":
        mono_range_extent, mono_cross_extent = threshold_extent(
            mono_image_db,
            mono_range_axis,
            mono_cross_axis,
            threshold_db=-12.0,
        )
        mimo_range_extent, mimo_cross_extent = threshold_extent(
            mimo_image_db,
            mimo_range_axis,
            mimo_cross_axis,
            threshold_db=-12.0,
        )
        metrics["mono_range_extent_m"] = mono_range_extent
        metrics["mono_cross_extent_m"] = mono_cross_extent
        metrics["mimo_range_extent_m"] = mimo_range_extent
        metrics["mimo_cross_extent_m"] = mimo_cross_extent
        metrics["status"] = bool(
            mono_cross_extent >= 0.5
            and mimo_cross_extent >= 0.5
            and mono_range_extent <= 2.0
            and mimo_range_extent <= 2.0
        )
        metrics["summary"] = (
            f"mono_extent=({mono_range_extent:.2f}, {mono_cross_extent:.2f}) m, "
            f"mimo_extent=({mimo_range_extent:.2f}, {mimo_cross_extent:.2f}) m"
        )
    else:
        mono_range_extent, mono_cross_extent = threshold_extent(
            mono_image_db,
            mono_range_axis,
            mono_cross_axis,
            threshold_db=-15.0,
        )
        mimo_range_extent, mimo_cross_extent = threshold_extent(
            mimo_image_db,
            mimo_range_axis,
            mimo_cross_axis,
            threshold_db=-15.0,
        )
        metrics["mono_range_extent_m"] = mono_range_extent
        metrics["mono_cross_extent_m"] = mono_cross_extent
        metrics["mimo_range_extent_m"] = mimo_range_extent
        metrics["mimo_cross_extent_m"] = mimo_cross_extent
        metrics["status"] = bool(
            mono_range_extent >= 1.0
            and mimo_range_extent >= 1.0
            and mono_cross_extent >= 2.5
            and mimo_cross_extent >= 1.8
        )
        metrics["summary"] = (
            f"mono_extent=({mono_range_extent:.2f}, {mono_cross_extent:.2f}) m, "
            f"mimo_extent=({mimo_range_extent:.2f}, {mimo_cross_extent:.2f}) m"
        )

    return {
        "name": target.name,
        "description": target.description,
        "status": bool(metrics["status"]),
        "summary": str(metrics["summary"]),
        "metrics": metrics,
        "points": target.points,
        "mono_image_db": mono_image_db,
        "mono_range_axis_m": mono_range_axis,
        "mono_cross_range_axis_m": mono_cross_axis,
        "mimo_image_db": mimo_image_db,
        "mimo_range_axis_m": mimo_range_axis,
        "mimo_cross_range_axis_m": mimo_cross_axis,
    }


def save_validation_overview(output_path: Path, cases: list[dict[str, object]], dynamic_range_db: float) -> None:
    figure, axes = plt.subplots(len(cases), 3, figsize=(16, 3.8 * len(cases)), constrained_layout=True)
    if len(cases) == 1:
        axes = np.asarray([axes])

    for row_index, case in enumerate(cases):
        points = np.asarray(case["points"])
        mono_image_db = np.asarray(case["mono_image_db"])
        mono_range_axis = np.asarray(case["mono_range_axis_m"])
        mono_cross_axis = np.asarray(case["mono_cross_range_axis_m"])
        mimo_image_db = np.asarray(case["mimo_image_db"])
        mimo_range_axis = np.asarray(case["mimo_range_axis_m"])
        mimo_cross_axis = np.asarray(case["mimo_cross_range_axis_m"])

        axes[row_index, 0].scatter(points[:, 0], points[:, 2], s=10.0, alpha=0.75, linewidths=0.0)
        axes[row_index, 0].set_title(f"{case['name']} | scene")
        axes[row_index, 0].set_xlabel("x [m]")
        axes[row_index, 0].set_ylabel("z [m]")
        axes[row_index, 0].set_aspect("equal")
        axes[row_index, 0].grid(True, alpha=0.2)
        axes[row_index, 0].text(
            0.02,
            0.02,
            f"status={case['status']}\n{case['summary']}",
            transform=axes[row_index, 0].transAxes,
            ha="left",
            va="bottom",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "0.8"},
        )

        mono_cropped, mono_range_cropped = crop_range_window(mono_image_db, mono_range_axis, dynamic_range_db)
        mono_extent = [mono_range_cropped[0], mono_range_cropped[-1], mono_cross_axis[0], mono_cross_axis[-1]]
        axes[row_index, 1].imshow(
            mono_cropped,
            extent=mono_extent,
            aspect="auto",
            origin="lower",
            cmap="magma",
            vmin=-dynamic_range_db,
            vmax=0.0,
        )
        axes[row_index, 1].set_title(f"{case['name']} | mono")
        axes[row_index, 1].set_xlabel("Relative range [m]")
        axes[row_index, 1].set_ylabel("Cross-range [m]")

        mimo_cropped, mimo_range_cropped = crop_range_window(mimo_image_db, mimo_range_axis, dynamic_range_db)
        mimo_extent = [mimo_range_cropped[0], mimo_range_cropped[-1], mimo_cross_axis[0], mimo_cross_axis[-1]]
        axes[row_index, 2].imshow(
            mimo_cropped,
            extent=mimo_extent,
            aspect="auto",
            origin="lower",
            cmap="magma",
            vmin=-dynamic_range_db,
            vmax=0.0,
        )
        axes[row_index, 2].set_title(f"{case['name']} | MIMO max")
        axes[row_index, 2].set_xlabel("Relative range [m]")
        axes[row_index, 2].set_ylabel("Cross-range [m]")

    figure.suptitle("Reference target validation suite")
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small automatic validation suite on synthetic reference targets.")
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
    parser.add_argument("--prf-hz", type=float, default=1200.0, help="Overall PRF for MIMO, mono PRF for baseline.")
    parser.add_argument("--pulses-per-tx", type=int, default=24, help="Number of pulses per transmitter.")
    parser.add_argument("--angle-span-deg", type=float, default=8.0, help="Total aspect angle span.")
    parser.add_argument("--stand-off-m", type=float, default=1200.0, help="Radar-to-target center distance.")
    parser.add_argument("--dynamic-range-db", type=float, default=35.0, help="Displayed image dynamic range.")
    parser.add_argument("--radar-axis", choices=["x", "y", "z"], default="x", help="Radar line-of-sight axis.")
    parser.add_argument("--rotation-axis", choices=["x", "y", "z"], default="y", help="Synthetic aperture rotation axis.")
    parser.add_argument("--array-axis", choices=["x", "y", "z"], default="z", help="Axis of Tx/Rx arrays.")
    parser.add_argument("--tx-count", type=int, default=4, help="Number of transmitters for MIMO validation.")
    parser.add_argument("--rx-count", type=int, default=4, help="Number of receivers for MIMO validation.")
    parser.add_argument("--tx-spacing-m", type=float, default=0.45, help="Spacing between transmitters.")
    parser.add_argument("--rx-spacing-m", type=float, default=0.45, help="Spacing between receivers.")
    parser.add_argument("--output-prefix", type=Path, default=None, help="Prefix for overview PNG and JSON report.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample_count = int(round((args.chirp_duration_us * 1e-6) * (args.sample_rate_mhz * 1e6)))
    range_fft_size = args.range_fft_size or next_power_of_two(sample_count)
    if range_fft_size < sample_count:
        raise ValueError("range_fft_size must be at least the chirp sample count.")

    total_pulses = args.tx_count * args.pulses_per_tx
    mono_config = FmcwRadarConfig(
        carrier_hz=args.carrier_ghz * 1e9,
        bandwidth_hz=args.bandwidth_mhz * 1e6,
        chirp_duration_s=args.chirp_duration_us * 1e-6,
        sample_rate_hz=args.sample_rate_mhz * 1e6,
        range_fft_size=range_fft_size,
        prf_hz=args.prf_hz,
        angle_span_deg=args.angle_span_deg,
        pulse_count=total_pulses,
        stand_off_m=args.stand_off_m,
        scatterer_spacing_m=0.0,
        dynamic_range_db=args.dynamic_range_db,
        radar_axis=args.radar_axis,
        rotation_axis=args.rotation_axis,
    )
    mimo_config = FmcwMimoTdmConfig(
        carrier_hz=args.carrier_ghz * 1e9,
        bandwidth_hz=args.bandwidth_mhz * 1e6,
        chirp_duration_s=args.chirp_duration_us * 1e-6,
        sample_rate_hz=args.sample_rate_mhz * 1e6,
        range_fft_size=range_fft_size,
        prf_hz=args.prf_hz,
        pulses_per_tx=args.pulses_per_tx,
        angle_span_deg=args.angle_span_deg,
        stand_off_m=args.stand_off_m,
        scatterer_spacing_m=0.0,
        dynamic_range_db=args.dynamic_range_db,
        radar_axis=args.radar_axis,
        rotation_axis=args.rotation_axis,
        array_axis=args.array_axis,
        tx_spacing_m=args.tx_spacing_m,
        rx_spacing_m=args.rx_spacing_m,
        tx_count=args.tx_count,
        rx_count=args.rx_count,
    )

    cases = [evaluate_target(target, mono_config, mimo_config) for target in build_reference_suite()]
    output_prefix = args.output_prefix or (Path(__file__).resolve().parent.parent / "generated" / f"reference_validation_{args.tx_count}x{args.rx_count}")
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    save_validation_overview(output_prefix.with_suffix(".png"), cases, args.dynamic_range_db)

    summary = {
        "carrier_hz": mono_config.carrier_hz,
        "bandwidth_hz": mono_config.bandwidth_hz,
        "chirp_duration_s": mono_config.chirp_duration_s,
        "sample_rate_hz": mono_config.sample_rate_hz,
        "range_fft_size": mono_config.range_fft_size,
        "stand_off_m": mono_config.stand_off_m,
        "angle_span_deg": mono_config.angle_span_deg,
        "prf_hz": mono_config.prf_hz,
        "mono_pulse_count": mono_config.pulse_count,
        "mimo_tx_count": mimo_config.tx_count,
        "mimo_rx_count": mimo_config.rx_count,
        "mimo_pulses_per_tx": mimo_config.pulses_per_tx,
        "tx_spacing_m": mimo_config.tx_spacing_m,
        "rx_spacing_m": mimo_config.rx_spacing_m,
        "overall_status": all(bool(case["status"]) for case in cases),
        "cases": [
            {
                "name": case["name"],
                "description": case["description"],
                "status": case["status"],
                "summary": case["summary"],
                "metrics": case["metrics"],
            }
            for case in cases
        ],
    }
    output_prefix.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    for case in cases:
        print(f"{case['name']}: status={case['status']} | {case['summary']}")
    print(f"overall_status: {summary['overall_status']}")
    print(f"saved_png: {output_prefix.with_suffix('.png')}")
    print(f"saved_json: {output_prefix.with_suffix('.json')}")


if __name__ == "__main__":
    main()