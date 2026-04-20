"""Back-Projection imaging for FMCW MIMO-ISAR.

Implements time-domain Back-Projection as an alternative to the FFT-based
Range-Doppler algorithm.  Works for both monostatic and bistatic/MIMO
geometries with arbitrary element positions.

Key function
------------
bp_image(range_profiles, tx_positions, rx_positions, angles_per_tx,
         pixel_grid_range, pixel_grid_cross, stand_off_m, wavelength,
         range_axis, rotation_axis, radar_axis)

Returns a complex-valued image on the requested (range, cross-range) pixel grid.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radar_common import C, axis_vector, crop_range_window, rotation_matrix


# ---------------------------------------------------------------------------
# Core BP kernel
# ---------------------------------------------------------------------------


def bp_image(
    range_profiles: np.ndarray,
    tx_positions: np.ndarray,
    rx_positions: np.ndarray,
    angles_per_tx: np.ndarray,
    pixel_range: np.ndarray,
    pixel_cross: np.ndarray,
    stand_off_m: float,
    wavelength: float,
    range_axis: np.ndarray,
    rotation_axis: str = "y",
    radar_axis: str = "x",
    array_axis: str = "z",
) -> np.ndarray:
    """Time-domain Back-Projection for FMCW MIMO-ISAR.

    Parameters
    ----------
    range_profiles : ndarray [tx, rx, pulse, range_bin]
        Complex range-compressed data (same as produced by
        ``synthesize_mimo_tdm_profiles``).
    tx_positions, rx_positions : ndarray [N, 3]
        Physical element positions at zero rotation angle.
    angles_per_tx : ndarray [tx, pulses_per_tx]
        Rotation angle (rad) for each Tx pulse.
    pixel_range, pixel_cross : 1-D ndarrays
        Pixel grid coordinates in range and cross-range (meters,
        relative to target center).
    stand_off_m : float
        Nominal radar-to-target distance.
    wavelength : float
        Carrier wavelength (m).
    range_axis : 1-D ndarray
        *Relative* range axis of ``range_profiles`` (meters, zero = stand_off).
    rotation_axis, radar_axis, array_axis : str
        Coordinate system conventions (same as elsewhere in the codebase).

    Returns
    -------
    image : ndarray [len(pixel_cross), len(pixel_range)], complex128
        Coherently focused image.
    """
    tx_count, rx_count, pulses_per_tx, range_bins = range_profiles.shape
    n_cross = pixel_cross.size
    n_range = pixel_range.size

    radar_vec = axis_vector(radar_axis)
    cross_vec = axis_vector(array_axis)

    # Absolute range axis (from radar)
    abs_range_axis = range_axis + stand_off_m
    range_spacing = float(abs_range_axis[1] - abs_range_axis[0]) if range_bins > 1 else 1.0

    image = np.zeros((n_cross, n_range), dtype=np.complex128)

    for tx_idx in range(tx_count):
        for rx_idx in range(rx_count):
            for pulse_idx in range(pulses_per_tx):
                angle = float(angles_per_tx[tx_idx, pulse_idx])
                rot = rotation_matrix(rotation_axis, -angle)

                tx_pos = tx_positions[tx_idx]
                rx_pos = rx_positions[rx_idx]

                profile = range_profiles[tx_idx, rx_idx, pulse_idx]

                for ci in range(n_cross):
                    for ri in range(n_range):
                        # Pixel position in rotated target frame → lab frame
                        target_pos = pixel_range[ri] * radar_vec + pixel_cross[ci] * cross_vec
                        lab_pos = rot @ target_pos

                        r_tx = float(np.linalg.norm(tx_pos - lab_pos))
                        r_rx = float(np.linalg.norm(rx_pos - lab_pos))
                        r_total = 0.5 * (r_tx + r_rx)

                        # Interpolate range profile
                        frac_bin = (r_total - abs_range_axis[0]) / range_spacing
                        bin_lo = int(np.floor(frac_bin))
                        if bin_lo < 0 or bin_lo + 1 >= range_bins:
                            continue
                        alpha = frac_bin - bin_lo
                        sample = (1.0 - alpha) * profile[bin_lo] + alpha * profile[bin_lo + 1]

                        # Phase compensation (matched filter)
                        phase = np.exp(1j * 4.0 * np.pi * r_total / wavelength)
                        image[ci, ri] += sample * phase

    return image


def bp_image_fast(
    range_profiles: np.ndarray,
    tx_positions: np.ndarray,
    rx_positions: np.ndarray,
    angles_per_tx: np.ndarray,
    pixel_range: np.ndarray,
    pixel_cross: np.ndarray,
    stand_off_m: float,
    wavelength: float,
    range_axis: np.ndarray,
    rotation_axis: str = "y",
    radar_axis: str = "x",
    array_axis: str = "z",
) -> np.ndarray:
    """Vectorised Back-Projection — same interface as bp_image but ~100x faster.

    Vectorises over the pixel grid for each (tx, rx, pulse) triplet.
    """
    tx_count, rx_count, pulses_per_tx, range_bins = range_profiles.shape
    n_cross = pixel_cross.size
    n_range = pixel_range.size

    radar_vec = axis_vector(radar_axis)
    cross_vec = axis_vector(array_axis)

    abs_range_axis = range_axis + stand_off_m
    range_start = float(abs_range_axis[0])
    range_spacing = float(abs_range_axis[1] - abs_range_axis[0]) if range_bins > 1 else 1.0

    # Pixel grid in target frame: shape [n_cross, n_range, 3]
    pixel_positions = (
        pixel_range[None, :, None] * radar_vec[None, None, :]
        + pixel_cross[:, None, None] * cross_vec[None, None, :]
    )

    image = np.zeros((n_cross, n_range), dtype=np.complex128)

    for tx_idx in range(tx_count):
        for rx_idx in range(rx_count):
            tx_pos = tx_positions[tx_idx]
            rx_pos = rx_positions[rx_idx]

            for pulse_idx in range(pulses_per_tx):
                angle = float(angles_per_tx[tx_idx, pulse_idx])
                rot = rotation_matrix(rotation_axis, -angle)

                # Rotate pixel positions to lab frame: [n_cross, n_range, 3]
                lab_positions = np.einsum("ij,...j->...i", rot, pixel_positions)

                # Distances
                diff_tx = lab_positions - tx_pos[None, None, :]
                diff_rx = lab_positions - rx_pos[None, None, :]
                r_tx = np.sqrt(np.sum(diff_tx**2, axis=-1))
                r_rx = np.sqrt(np.sum(diff_rx**2, axis=-1))
                r_total = 0.5 * (r_tx + r_rx)

                # Interpolation indices
                frac_bin = (r_total - range_start) / range_spacing
                bin_lo = np.floor(frac_bin).astype(np.int64)
                alpha = frac_bin - bin_lo

                valid = (bin_lo >= 0) & (bin_lo + 1 < range_bins)
                bin_lo_safe = np.clip(bin_lo, 0, range_bins - 2)

                profile = range_profiles[tx_idx, rx_idx, pulse_idx]
                sample = (1.0 - alpha) * profile[bin_lo_safe] + alpha * profile[bin_lo_safe + 1]
                sample = np.where(valid, sample, 0.0)

                phase = np.exp(1j * 4.0 * np.pi * r_total / wavelength)
                image += sample * phase

    return image


def bp_image_db(image: np.ndarray, dynamic_range_db: float = 35.0) -> np.ndarray:
    magnitude = np.abs(image)
    peak = max(float(np.max(magnitude)), 1e-12)
    db = 20.0 * np.log10(np.maximum(magnitude / peak, 1e-12))
    return np.clip(db, -dynamic_range_db, 0.0)


# ---------------------------------------------------------------------------
# Convenience: MIMO back-projection from simulation results dict
# ---------------------------------------------------------------------------


def bp_from_results(
    results: dict,
    pixel_range: np.ndarray | None = None,
    pixel_cross: np.ndarray | None = None,
    n_range: int = 128,
    n_cross: int = 128,
    range_extent_m: float | None = None,
    cross_extent_m: float | None = None,
    stand_off_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run back-projection on results from simulate_mimo_tdm_scene*.

    Returns (image, pixel_range, pixel_cross).
    """
    range_profiles = np.asarray(results["range_profiles"])
    tx_positions = np.asarray(results["tx_positions_m"])
    rx_positions = np.asarray(results["rx_positions_m"])
    angles_per_tx = np.asarray(results["angles_per_tx_rad"])
    range_axis = np.asarray(results["range_axis_m"])
    wavelength = float(results["wavelength_m"])

    if stand_off_m is None:
        # Infer from tx/rx positions
        stand_off_m = float(0.5 * (
            np.linalg.norm(tx_positions, axis=1).mean()
            + np.linalg.norm(rx_positions, axis=1).mean()
        ))

    if pixel_range is None:
        if range_extent_m is None:
            range_extent_m = float(range_axis[-1] - range_axis[0]) * 0.5
        pixel_range = np.linspace(-range_extent_m, range_extent_m, n_range)

    if pixel_cross is None:
        if cross_extent_m is None:
            cross_range_axis = np.asarray(results["cross_range_axis_m"])
            cross_extent_m = float(cross_range_axis[-1] - cross_range_axis[0]) * 0.5
        pixel_cross = np.linspace(-cross_extent_m, cross_extent_m, n_cross)

    image = bp_image_fast(
        range_profiles,
        tx_positions,
        rx_positions,
        angles_per_tx,
        pixel_range,
        pixel_cross,
        stand_off_m,
        wavelength,
        range_axis,
    )
    return image, pixel_range, pixel_cross


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------


def save_bp_figure(
    output_path: Path,
    bp_img: np.ndarray,
    pixel_range: np.ndarray,
    pixel_cross: np.ndarray,
    rd_image_db: np.ndarray | None = None,
    rd_range_axis: np.ndarray | None = None,
    rd_cross_axis: np.ndarray | None = None,
    dynamic_range_db: float = 35.0,
    title: str = "Back-Projection",
) -> None:
    """Save a comparison figure: BP image (and optionally RD image side-by-side)."""
    bp_db = bp_image_db(bp_img, dynamic_range_db)
    has_rd = rd_image_db is not None and rd_range_axis is not None and rd_cross_axis is not None

    ncols = 2 if has_rd else 1
    fig, axes = plt.subplots(1, ncols, figsize=(6.0 * ncols, 5.0), constrained_layout=True)
    if ncols == 1:
        axes = [axes]

    bp_extent = [pixel_range[0], pixel_range[-1], pixel_cross[0], pixel_cross[-1]]
    axes[0].imshow(
        bp_db, extent=bp_extent, aspect="auto", origin="lower",
        cmap="magma", vmin=-dynamic_range_db, vmax=0.0,
    )
    axes[0].set_title(f"Back-Projection ({title})")
    axes[0].set_xlabel("Relative range [m]")
    axes[0].set_ylabel("Cross-range [m]")

    if has_rd:
        rd_cropped, rd_range_cropped = crop_range_window(rd_image_db, rd_range_axis, dynamic_range_db)
        rd_extent = [rd_range_cropped[0], rd_range_cropped[-1], rd_cross_axis[0], rd_cross_axis[-1]]
        axes[1].imshow(
            rd_cropped, extent=rd_extent, aspect="auto", origin="lower",
            cmap="magma", vmin=-dynamic_range_db, vmax=0.0,
        )
        axes[1].set_title("Range-Doppler (reference)")
        axes[1].set_xlabel("Relative range [m]")
        axes[1].set_ylabel("Cross-range [m]")

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Back-Projection on MIMO simulation results (.npz) and compare with Range-Doppler.",
    )
    parser.add_argument("input_npz", type=Path, help="Path to saved simulation .npz (from fmcw_mimo_tdm_from_stl).")
    parser.add_argument("--n-range", type=int, default=128, help="Number of range pixels.")
    parser.add_argument("--n-cross", type=int, default=128, help="Number of cross-range pixels.")
    parser.add_argument("--range-extent-m", type=float, default=None)
    parser.add_argument("--cross-extent-m", type=float, default=None)
    parser.add_argument("--stand-off-m", type=float, default=None)
    parser.add_argument("--dynamic-range-db", type=float, default=35.0)
    parser.add_argument("--output-png", type=Path, default=None)
    parser.add_argument("--output-npz", type=Path, default=None)
    args = parser.parse_args()

    data = dict(np.load(args.input_npz, allow_pickle=True))
    image, pixel_range, pixel_cross = bp_from_results(
        data,
        n_range=args.n_range,
        n_cross=args.n_cross,
        range_extent_m=args.range_extent_m,
        cross_extent_m=args.cross_extent_m,
        stand_off_m=args.stand_off_m,
    )

    output_stem = args.input_npz.stem
    output_dir = args.input_npz.parent

    if args.output_npz is None:
        args.output_npz = output_dir / f"{output_stem}_bp.npz"
    np.savez_compressed(
        args.output_npz,
        bp_image=image,
        pixel_range_m=pixel_range,
        pixel_cross_m=pixel_cross,
    )
    print(f"saved_npz: {args.output_npz}")

    # Try to get RD image for comparison
    rd_image_db = data.get("mimo_coherent_sum_db", data.get("mimo_max_projection_db"))
    rd_range = data.get("range_axis_m")
    rd_cross = data.get("cross_range_axis_m")

    if args.output_png is None:
        args.output_png = output_dir / f"{output_stem}_bp.png"
    save_bp_figure(
        args.output_png,
        image,
        pixel_range,
        pixel_cross,
        rd_image_db=rd_image_db,
        rd_range_axis=rd_range,
        rd_cross_axis=rd_cross,
        dynamic_range_db=args.dynamic_range_db,
        title=output_stem,
    )
    print(f"saved_png: {args.output_png}")


if __name__ == "__main__":
    main()
