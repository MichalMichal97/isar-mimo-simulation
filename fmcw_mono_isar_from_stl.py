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

RANGE_WINDOWS = {
    "none": lambda n: np.ones(n, dtype=np.float64),
    "hann": np.hanning,
    "hamming": np.hamming,
    "blackman": np.blackman,
}


@dataclass
class FmcwRadarConfig:
    carrier_hz: float
    bandwidth_hz: float
    chirp_duration_s: float
    sample_rate_hz: float
    range_fft_size: int
    prf_hz: float
    angle_span_deg: float
    pulse_count: int
    stand_off_m: float
    scatterer_spacing_m: float
    dynamic_range_db: float
    radar_axis: str
    rotation_axis: str
    range_window: str = "none"


def reference_chirp(config: FmcwRadarConfig) -> tuple[np.ndarray, np.ndarray]:
    sample_count = int(round(config.chirp_duration_s * config.sample_rate_hz))
    if sample_count < 8:
        raise ValueError("Chirp must contain at least 8 fast-time samples.")

    fast_time = np.arange(sample_count, dtype=np.float64) / config.sample_rate_hz
    chirp_slope = config.bandwidth_hz / config.chirp_duration_s
    chirp = np.exp(
        1j
        * 2.0
        * np.pi
        * (config.carrier_hz * fast_time + 0.5 * chirp_slope * fast_time**2)
    )
    return fast_time, chirp


def synthesize_deramped_profiles(
    points: np.ndarray,
    normals: np.ndarray,
    area_weights: np.ndarray,
    config: FmcwRadarConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    wavelength = C / config.carrier_hz
    chirp_slope = config.bandwidth_hz / config.chirp_duration_s
    fast_time, chirp = reference_chirp(config)
    radar_position = monostatic_radar_position(config.stand_off_m, config.radar_axis)
    angles = aperture_angles(config.angle_span_deg, config.pulse_count)

    target_radius = float(np.linalg.norm(points, axis=1).max())
    range_margin = 12.0 * (C / (2.0 * config.bandwidth_hz))
    max_range = config.stand_off_m + target_radius + range_margin
    max_beat_frequency = chirp_slope * (2.0 * max_range / C)
    nyquist_frequency = 0.5 * config.sample_rate_hz
    if max_beat_frequency >= nyquist_frequency:
        raise ValueError(
            "Beat frequency exceeds Nyquist. Increase sample rate or chirp duration. "
            f"max_beat={max_beat_frequency / 1e6:.3f} MHz, nyquist={nyquist_frequency / 1e6:.3f} MHz"
        )

    frequency_bin_hz = config.sample_rate_hz / config.range_fft_size
    positive_bin_count = config.range_fft_size // 2
    deramped_spectra = np.zeros((config.pulse_count, config.range_fft_size), dtype=np.complex128)

    for pulse_index, angle in enumerate(angles):
        _, ranges, amplitudes = monostatic_scatterer_response(
            points,
            normals,
            area_weights,
            radar_position,
            config.rotation_axis,
            float(angle),
        )

        tau = 2.0 * ranges / C
        beat_frequencies = chirp_slope * tau
        phases = np.exp(-1j * 2.0 * np.pi * config.carrier_hz * tau + 1j * np.pi * chirp_slope * tau**2)
        contributions = amplitudes * phases

        floating_bins = beat_frequencies / frequency_bin_hz
        left_bins = np.floor(floating_bins).astype(np.int64)
        fractions = floating_bins - left_bins
        valid = (left_bins >= 0) & (left_bins + 1 < positive_bin_count) & (amplitudes > 0.0)

        left_bins = left_bins[valid]
        fractions = fractions[valid]
        valid_contributions = contributions[valid]

        np.add.at(deramped_spectra[pulse_index], left_bins, valid_contributions * (1.0 - fractions))
        np.add.at(deramped_spectra[pulse_index], left_bins + 1, valid_contributions * fractions)

    beat_signals = np.fft.ifft(deramped_spectra, axis=1)

    if config.range_window != "none":
        window_fn = RANGE_WINDOWS.get(config.range_window, RANGE_WINDOWS["hann"])
        sample_count = int(round(config.chirp_duration_s * config.sample_rate_hz))
        range_window = np.zeros(config.range_fft_size, dtype=np.float64)
        range_window[:sample_count] = window_fn(sample_count)
        windowed_beat = beat_signals * range_window[None, :]
        range_profiles = np.fft.fft(windowed_beat, axis=1)[:, :positive_bin_count]
    else:
        range_profiles = np.fft.fft(beat_signals, axis=1)[:, :positive_bin_count]

    absolute_range_axis = np.arange(positive_bin_count, dtype=np.float64) * frequency_bin_hz * C / (2.0 * chirp_slope)
    relative_range_axis = absolute_range_axis - config.stand_off_m

    return (
        beat_signals,
        range_profiles,
        relative_range_axis,
        angles,
        radar_position,
        chirp,
        fast_time,
        wavelength,
    )


def default_output_prefix(input_path: Path) -> Path:
    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir.parent / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem.replace(" ", "_").replace(".", "_").lower()
    return output_dir / f"{stem}_fmcw_mono"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a monostatic FMCW ISAR baseline directly from an STL file.")
    parser.add_argument("input_stl", type=Path, help="Path to the STL model.")
    parser.add_argument("--carrier-ghz", type=float, default=10.0, help="Carrier frequency in GHz.")
    parser.add_argument("--bandwidth-mhz", type=float, default=800.0, help="Bandwidth in MHz.")
    parser.add_argument("--chirp-duration-us", type=float, default=100.0, help="Chirp duration in microseconds.")
    parser.add_argument("--sample-rate-mhz", type=float, default=160.0, help="Fast-time ADC sample rate in MHz.")
    parser.add_argument("--range-fft-size", type=int, default=None, help="Range FFT size. Default: next power of two of the chirp sample count.")
    parser.add_argument("--prf-hz", type=float, default=1200.0, help="Pulse repetition frequency.")
    parser.add_argument("--pulse-count", type=int, default=256, help="Number of pulses in the coherent burst.")
    parser.add_argument("--angle-span-deg", type=float, default=10.0, help="Total aspect angle span.")
    parser.add_argument("--stand-off-m", type=float, default=1200.0, help="Radar-to-target center distance.")
    parser.add_argument("--scatterer-spacing-m", type=float, default=0.25, help="Scatterer sampling spacing.")
    parser.add_argument("--dynamic-range-db", type=float, default=35.0, help="Displayed image dynamic range.")
    parser.add_argument("--radar-axis", choices=["x", "y", "z"], default="x", help="Radar line-of-sight axis.")
    parser.add_argument("--rotation-axis", choices=["x", "y", "z"], default="y", help="Synthetic aperture rotation axis.")
    parser.add_argument("--range-window", choices=list(RANGE_WINDOWS.keys()), default="hann", help="Window applied to beat signal before range FFT.")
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

    sample_count = int(round((args.chirp_duration_us * 1e-6) * (args.sample_rate_mhz * 1e6)))
    range_fft_size = args.range_fft_size or next_power_of_two(sample_count)
    if range_fft_size < sample_count:
        raise ValueError("range_fft_size must be at least the chirp sample count.")

    config = FmcwRadarConfig(
        carrier_hz=args.carrier_ghz * 1e9,
        bandwidth_hz=args.bandwidth_mhz * 1e6,
        chirp_duration_s=args.chirp_duration_us * 1e-6,
        sample_rate_hz=args.sample_rate_mhz * 1e6,
        range_fft_size=range_fft_size,
        prf_hz=args.prf_hz,
        angle_span_deg=args.angle_span_deg,
        pulse_count=args.pulse_count,
        stand_off_m=args.stand_off_m,
        scatterer_spacing_m=args.scatterer_spacing_m,
        dynamic_range_db=args.dynamic_range_db,
        radar_axis=args.radar_axis,
        rotation_axis=args.rotation_axis,
        range_window=args.range_window,
    )

    beat_signals, range_profiles, range_axis, angles, radar_position, chirp, fast_time, wavelength = synthesize_deramped_profiles(
        cloud.points,
        cloud.normals,
        cloud.area_weights,
        config,
    )

    image = range_doppler_image(range_profiles)
    image_mag = np.abs(image)
    image_db = 20.0 * np.log10(np.maximum(image_mag / np.max(image_mag), 1e-12))
    cross_axis = cross_range_axis(config.prf_hz, config.pulse_count, config.angle_span_deg, wavelength)

    output_prefix = args.output_prefix or default_output_prefix(input_path)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_prefix.with_suffix(".npz"),
        fast_time_s=fast_time,
        reference_chirp=chirp.astype(np.complex64),
        beat_signals=beat_signals.astype(np.complex64),
        range_profiles=range_profiles.astype(np.complex64),
        range_axis_m=range_axis,
        cross_range_axis_m=cross_axis,
        image_db=image_db.astype(np.float32),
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
        "FMCW monostatic ISAR image",
        "FMCW monostatic ISAR generated from STL scatterers",
    )

    chirp_slope = config.bandwidth_hz / config.chirp_duration_s
    range_bin_spacing = C * config.sample_rate_hz / (2.0 * chirp_slope * config.range_fft_size)
    metadata = {
        "input_stl": str(input_path),
        "carrier_hz": config.carrier_hz,
        "bandwidth_hz": config.bandwidth_hz,
        "chirp_duration_s": config.chirp_duration_s,
        "sample_rate_hz": config.sample_rate_hz,
        "range_fft_size": config.range_fft_size,
        "prf_hz": config.prf_hz,
        "pulse_count": config.pulse_count,
        "angle_span_deg": config.angle_span_deg,
        "stand_off_m": config.stand_off_m,
        "scatterer_spacing_m": config.scatterer_spacing_m,
        "radar_axis": config.radar_axis,
        "rotation_axis": config.rotation_axis,
        "wavelength_m": wavelength,
        "chirp_slope_hz_per_s": chirp_slope,
        "range_resolution_m": C / (2.0 * config.bandwidth_hz),
        "range_bin_spacing_m": range_bin_spacing,
        "fast_time_sample_count": int(fast_time.size),
        "scatterer_count": int(cloud.points.shape[0]),
        "simulation_backend": "frequency-domain synthesis of deramped beat spectrum",
    }
    output_prefix.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"input: {input_path}")
    print(f"scatterers: {cloud.points.shape[0]}")
    print(f"carrier_ghz: {config.carrier_hz / 1e9:.3f}")
    print(f"bandwidth_mhz: {config.bandwidth_hz / 1e6:.3f}")
    print(f"chirp_duration_us: {config.chirp_duration_s * 1e6:.3f}")
    print(f"sample_rate_mhz: {config.sample_rate_hz / 1e6:.3f}")
    print(f"range_fft_size: {config.range_fft_size}")
    print(f"range_resolution_m: {C / (2.0 * config.bandwidth_hz):.4f}")
    print(f"range_bin_spacing_m: {range_bin_spacing:.4f}")
    print(f"saved_npz: {output_prefix.with_suffix('.npz')}")
    print(f"saved_png: {output_prefix.with_suffix('.png')}")
    print(f"saved_json: {output_prefix.with_suffix('.json')}")


if __name__ == "__main__":
    main()