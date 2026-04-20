from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from radar_common import (
    C,
    aperture_angles,
    cross_range_axis,
    monostatic_radar_position,
    monostatic_scatterer_response,
    next_power_of_two,
    range_doppler_image,
    save_isar_figure,
)
from stl_scatterers import build_scatterer_cloud, load_stl


@dataclass
class RadarConfig:
    carrier_hz: float
    bandwidth_hz: float
    prf_hz: float
    angle_span_deg: float
    pulse_count: int
    stand_off_m: float
    scatterer_spacing_m: float
    dynamic_range_db: float
    radar_axis: str
    rotation_axis: str


def simulate_range_profiles(
    points: np.ndarray,
    normals: np.ndarray,
    area_weights: np.ndarray,
    config: RadarConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    wavelength = C / config.carrier_hz
    range_resolution = C / (2.0 * config.bandwidth_hz)
    target_radius = float(np.linalg.norm(points, axis=1).max())
    range_margin = 12.0 * range_resolution
    range_min = config.stand_off_m - target_radius - range_margin
    range_max = config.stand_off_m + target_radius + range_margin
    required_bins = math.ceil((range_max - range_min) / range_resolution) + 2
    range_bin_count = max(128, next_power_of_two(required_bins))
    range_axis = range_min + np.arange(range_bin_count) * range_resolution - config.stand_off_m

    radar_position = monostatic_radar_position(config.stand_off_m, config.radar_axis)
    angles = aperture_angles(config.angle_span_deg, config.pulse_count)

    profiles = np.zeros((config.pulse_count, range_bin_count), dtype=np.complex128)
    for pulse_index, angle in enumerate(angles):
        _, ranges, amplitudes = monostatic_scatterer_response(
            points,
            normals,
            area_weights,
            radar_position,
            config.rotation_axis,
            float(angle),
        )
        phases = np.exp(-1j * 4.0 * np.pi * ranges / wavelength)
        contributions = amplitudes * phases

        floating_bins = (ranges - range_min) / range_resolution
        left_bins = np.floor(floating_bins).astype(np.int64)
        fractions = floating_bins - left_bins
        valid = (left_bins >= 0) & (left_bins + 1 < range_bin_count) & (amplitudes > 0.0)

        left_bins = left_bins[valid]
        fractions = fractions[valid]
        valid_contributions = contributions[valid]

        np.add.at(profiles[pulse_index], left_bins, valid_contributions * (1.0 - fractions))
        np.add.at(profiles[pulse_index], left_bins + 1, valid_contributions * fractions)

    return profiles, range_axis, angles, radar_position


def default_output_prefix(input_path: Path) -> Path:
    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir.parent / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem.replace(" ", "_").replace(".", "_").lower()
    return output_dir / f"{stem}_simple_isar"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a first ISAR image directly from an STL file.")
    parser.add_argument("input_stl", type=Path, help="Path to the STL model.")
    parser.add_argument("--carrier-ghz", type=float, default=10.0, help="Carrier frequency in GHz.")
    parser.add_argument("--bandwidth-mhz", type=float, default=800.0, help="Bandwidth in MHz.")
    parser.add_argument("--prf-hz", type=float, default=1200.0, help="Pulse repetition frequency.")
    parser.add_argument("--pulse-count", type=int, default=256, help="Number of pulses in the coherent burst.")
    parser.add_argument("--angle-span-deg", type=float, default=10.0, help="Total aspect angle span.")
    parser.add_argument("--stand-off-m", type=float, default=1200.0, help="Radar-to-target center distance.")
    parser.add_argument("--scatterer-spacing-m", type=float, default=0.25, help="Scatterer sampling spacing.")
    parser.add_argument("--dynamic-range-db", type=float, default=35.0, help="Displayed image dynamic range.")
    parser.add_argument("--radar-axis", choices=["x", "y", "z"], default="x", help="Radar line-of-sight axis.")
    parser.add_argument("--rotation-axis", choices=["x", "y", "z"], default="y", help="Synthetic aperture rotation axis.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed used for surface sampling.")
    parser.add_argument("--output-prefix", type=Path, default=None, help="Prefix for output files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input_stl.resolve()
    triangles = load_stl(input_path)
    cloud = build_scatterer_cloud(
        triangles=triangles,
        spacing_m=args.scatterer_spacing_m,
        seed=args.seed,
        center_model=True,
    )

    config = RadarConfig(
        carrier_hz=args.carrier_ghz * 1e9,
        bandwidth_hz=args.bandwidth_mhz * 1e6,
        prf_hz=args.prf_hz,
        angle_span_deg=args.angle_span_deg,
        pulse_count=args.pulse_count,
        stand_off_m=args.stand_off_m,
        scatterer_spacing_m=args.scatterer_spacing_m,
        dynamic_range_db=args.dynamic_range_db,
        radar_axis=args.radar_axis,
        rotation_axis=args.rotation_axis,
    )

    profiles, range_axis, angles, radar_position = simulate_range_profiles(
        cloud.points,
        cloud.normals,
        cloud.area_weights,
        config,
    )
    image = range_doppler_image(profiles)
    image_mag = np.abs(image)
    image_db = 20.0 * np.log10(np.maximum(image_mag / np.max(image_mag), 1e-12))

    wavelength = C / config.carrier_hz
    cross_axis = cross_range_axis(config.prf_hz, config.pulse_count, config.angle_span_deg, wavelength)

    output_prefix = args.output_prefix or default_output_prefix(input_path)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_prefix.with_suffix(".npz"),
        range_profiles=profiles,
        range_axis_m=range_axis,
        cross_range_axis_m=cross_axis,
        image_db=image_db,
        angles_rad=angles,
        radar_position_m=radar_position,
        scatterer_points=cloud.points,
        scatterer_normals=cloud.normals,
        scatterer_area_weights=cloud.area_weights,
    )
    save_isar_figure(
        output_prefix.with_suffix(".png"),
        cloud.points,
        image_db,
        range_axis,
        cross_axis,
        config.dynamic_range_db,
        "Simple ISAR image",
        "ISAR image generated from STL scatterers",
    )

    metadata = {
        "input_stl": str(input_path),
        "carrier_hz": config.carrier_hz,
        "bandwidth_hz": config.bandwidth_hz,
        "prf_hz": config.prf_hz,
        "pulse_count": config.pulse_count,
        "angle_span_deg": config.angle_span_deg,
        "stand_off_m": config.stand_off_m,
        "scatterer_spacing_m": config.scatterer_spacing_m,
        "radar_axis": config.radar_axis,
        "rotation_axis": config.rotation_axis,
        "wavelength_m": wavelength,
        "range_resolution_m": C / (2.0 * config.bandwidth_hz),
        "scatterer_count": int(cloud.points.shape[0]),
    }
    output_prefix.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"input: {input_path}")
    print(f"scatterers: {cloud.points.shape[0]}")
    print(f"carrier_ghz: {config.carrier_hz / 1e9:.3f}")
    print(f"bandwidth_mhz: {config.bandwidth_hz / 1e6:.3f}")
    print(f"range_resolution_m: {C / (2.0 * config.bandwidth_hz):.4f}")
    print(f"saved_npz: {output_prefix.with_suffix('.npz')}")
    print(f"saved_png: {output_prefix.with_suffix('.png')}")
    print(f"saved_json: {output_prefix.with_suffix('.json')}")


if __name__ == "__main__":
    main()
