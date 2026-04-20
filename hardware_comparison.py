"""Hardware-vs-simulation comparison framework for MIMO-ISAR.

Loads hardware recordings from .npz files captured on USRP E320 or
Xilinx ZCU111, runs the identical FMCW MIMO processing pipeline, and
computes comparison metrics against simulation.

Supported hardware data format (expected keys in .npz):
    raw_iq          : complex128 [pulses, fast_time_samples]  — or —
    range_profiles  : complex128 [tx, rx, pulses, range_bins]  (pre-processed)
    carrier_hz      : scalar
    bandwidth_hz    : scalar
    chirp_duration_s: scalar
    sample_rate_hz  : scalar
    prf_hz          : scalar
    tx_positions_m  : [tx_count, 3]
    rx_positions_m  : [rx_count, 3]
    stand_off_m     : scalar
    angle_span_deg  : scalar  (if ISAR rotation is known)

Usage
-----
    python hardware_comparison.py hw_data.npz sim_results.npz --output-dir compare_output/

Or as a library:
    from hardware_comparison import compare_results, ComparisonMetrics
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radar_common import C, crop_range_window, range_doppler_image


# ---------------------------------------------------------------------------
# Comparison metrics
# ---------------------------------------------------------------------------


@dataclass
class ComparisonMetrics:
    """Quantitative comparison metrics between two images."""

    peak_range_offset_m: float
    peak_cross_range_offset_m: float
    peak_magnitude_ratio_db: float
    image_correlation: float
    structural_similarity: float
    pslr_sim_db: float
    pslr_hw_db: float
    islr_sim_db: float
    islr_hw_db: float
    entropy_sim: float
    entropy_hw: float


def _normalized_magnitude(image: np.ndarray) -> np.ndarray:
    mag = np.abs(image).astype(np.float64)
    peak = max(float(np.max(mag)), 1e-12)
    return mag / peak


def _image_entropy(image: np.ndarray) -> float:
    intensity = np.abs(image.ravel()) ** 2
    total = float(np.sum(intensity))
    if total <= 0.0:
        return 0.0
    p = intensity / total
    p = p[p > 0]
    return -float(np.sum(p * np.log(p)))


def _structural_similarity(
    img_a: np.ndarray,
    img_b: np.ndarray,
    c1: float = 1e-4,
    c2: float = 1e-4,
) -> float:
    """Simplified SSIM between two normalized magnitude images."""
    a = _normalized_magnitude(img_a).ravel()
    b = _normalized_magnitude(img_b).ravel()

    mu_a = float(np.mean(a))
    mu_b = float(np.mean(b))
    sigma_a = float(np.std(a))
    sigma_b = float(np.std(b))
    sigma_ab = float(np.mean((a - mu_a) * (b - mu_b)))

    numerator = (2.0 * mu_a * mu_b + c1) * (2.0 * sigma_ab + c2)
    denominator = (mu_a**2 + mu_b**2 + c1) * (sigma_a**2 + sigma_b**2 + c2)
    return float(numerator / max(denominator, 1e-30))


def _peak_sidelobe_ratio(image_db: np.ndarray, guard: int = 2) -> float:
    peak_row, peak_col = np.unravel_index(np.argmax(image_db), image_db.shape)
    mask = np.ones(image_db.shape, dtype=bool)
    r0 = max(peak_row - guard, 0)
    r1 = min(peak_row + guard + 1, image_db.shape[0])
    c0 = max(peak_col - guard, 0)
    c1 = min(peak_col + guard + 1, image_db.shape[1])
    mask[r0:r1, c0:c1] = False
    if not np.any(mask):
        return 0.0
    return abs(float(np.max(image_db[mask])))


def _integrated_sidelobe_ratio(image: np.ndarray, guard: int = 2) -> float:
    power = np.abs(image).astype(np.float64) ** 2
    peak_row, peak_col = np.unravel_index(np.argmax(power), power.shape)
    mask = np.ones(power.shape, dtype=bool)
    r0 = max(peak_row - guard, 0)
    r1 = min(peak_row + guard + 1, power.shape[0])
    c0 = max(peak_col - guard, 0)
    c1 = min(peak_col + guard + 1, power.shape[1])
    mask[r0:r1, c0:c1] = False
    ml = float(np.sum(power[~mask]))
    sl = float(np.sum(power[mask]))
    if ml <= 0:
        return 0.0
    return 10.0 * np.log10(max(sl, 1e-30) / ml)


def _image_db(image: np.ndarray) -> np.ndarray:
    mag = np.abs(image).astype(np.float64)
    peak = max(float(np.max(mag)), 1e-12)
    return 20.0 * np.log10(np.maximum(mag / peak, 1e-12))


def compare_images(
    sim_image: np.ndarray,
    hw_image: np.ndarray,
    range_axis: np.ndarray,
    cross_axis: np.ndarray,
) -> ComparisonMetrics:
    """Compute comparison metrics between simulation and hardware images.

    Both images must share the same pixel grid (range_axis, cross_axis).
    """
    sim_db = _image_db(sim_image)
    hw_db = _image_db(hw_image)

    sim_peak_idx = np.unravel_index(np.argmax(np.abs(sim_image)), sim_image.shape)
    hw_peak_idx = np.unravel_index(np.argmax(np.abs(hw_image)), hw_image.shape)

    peak_range_offset = float(range_axis[hw_peak_idx[1]] - range_axis[sim_peak_idx[1]])
    peak_cross_offset = float(cross_axis[hw_peak_idx[0]] - cross_axis[sim_peak_idx[0]])
    peak_ratio_db = 20.0 * np.log10(
        max(float(np.max(np.abs(hw_image))), 1e-30)
        / max(float(np.max(np.abs(sim_image))), 1e-30)
    )

    sim_norm = _normalized_magnitude(sim_image).ravel()
    hw_norm = _normalized_magnitude(hw_image).ravel()
    if sim_norm.size != hw_norm.size:
        min_size = min(sim_norm.size, hw_norm.size)
        sim_norm = sim_norm[:min_size]
        hw_norm = hw_norm[:min_size]
    correlation = float(np.corrcoef(sim_norm, hw_norm)[0, 1])
    ssim = _structural_similarity(sim_image, hw_image)

    return ComparisonMetrics(
        peak_range_offset_m=peak_range_offset,
        peak_cross_range_offset_m=peak_cross_offset,
        peak_magnitude_ratio_db=float(peak_ratio_db),
        image_correlation=correlation,
        structural_similarity=ssim,
        pslr_sim_db=_peak_sidelobe_ratio(sim_db),
        pslr_hw_db=_peak_sidelobe_ratio(hw_db),
        islr_sim_db=_integrated_sidelobe_ratio(sim_image),
        islr_hw_db=_integrated_sidelobe_ratio(hw_image),
        entropy_sim=_image_entropy(sim_image),
        entropy_hw=_image_entropy(hw_image),
    )


# ---------------------------------------------------------------------------
# Hardware data loading and processing
# ---------------------------------------------------------------------------


def load_hardware_data(path: Path) -> dict:
    """Load hardware .npz and return a dict with standardised keys."""
    data = dict(np.load(path, allow_pickle=True))
    return data


def process_hardware_range_profiles(
    raw_iq: np.ndarray,
    carrier_hz: float,
    bandwidth_hz: float,
    chirp_duration_s: float,
    sample_rate_hz: float,
    range_fft_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dechirp and range-compress raw IQ data.

    Parameters
    ----------
    raw_iq : ndarray [pulses, fast_time_samples]
    Returns range_profiles [pulses, range_bins] and range_axis [range_bins].
    """
    pulse_count, sample_count = raw_iq.shape
    if range_fft_size is None:
        range_fft_size = 1
        while range_fft_size < sample_count:
            range_fft_size *= 2

    chirp_slope = bandwidth_hz / chirp_duration_s
    fast_time = np.arange(sample_count, dtype=np.float64) / sample_rate_hz
    reference = np.exp(
        1j * 2.0 * np.pi * (carrier_hz * fast_time + 0.5 * chirp_slope * fast_time**2)
    )

    dechirped = raw_iq * np.conj(reference)[None, :]
    range_profiles = np.fft.fft(dechirped, n=range_fft_size, axis=-1)
    positive_bins = range_fft_size // 2
    range_profiles = range_profiles[:, :positive_bins]

    freq_bin_hz = sample_rate_hz / range_fft_size
    range_axis = np.arange(positive_bins, dtype=np.float64) * freq_bin_hz * C / (2.0 * chirp_slope)
    return range_profiles, range_axis


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------


def save_comparison_figure(
    output_path: Path,
    sim_image: np.ndarray,
    hw_image: np.ndarray,
    range_axis: np.ndarray,
    cross_axis: np.ndarray,
    metrics: ComparisonMetrics,
    dynamic_range_db: float = 35.0,
    title: str = "Simulation vs Hardware",
) -> None:
    sim_db = _image_db(sim_image)
    hw_db = _image_db(hw_image)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    extent = [range_axis[0], range_axis[-1], cross_axis[0], cross_axis[-1]]

    for ax, img, label in [
        (axes[0], sim_db, "Simulation"),
        (axes[1], hw_db, "Hardware"),
    ]:
        ax.imshow(
            img, extent=extent, aspect="auto", origin="lower",
            cmap="magma", vmin=-dynamic_range_db, vmax=0.0,
        )
        ax.set_title(label)
        ax.set_xlabel("Relative range [m]")
        ax.set_ylabel("Cross-range [m]")

    # Difference plot
    diff = hw_db - sim_db
    im = axes[2].imshow(
        diff, extent=extent, aspect="auto", origin="lower",
        cmap="RdBu_r", vmin=-10, vmax=10,
    )
    axes[2].set_title("Difference (HW - Sim) [dB]")
    axes[2].set_xlabel("Relative range [m]")
    axes[2].set_ylabel("Cross-range [m]")
    fig.colorbar(im, ax=axes[2], shrink=0.8, label="dB")

    fig.suptitle(
        f"{title}\n"
        f"Correlation={metrics.image_correlation:.3f}  "
        f"SSIM={metrics.structural_similarity:.3f}  "
        f"ΔRange={metrics.peak_range_offset_m:.3f} m  "
        f"ΔCross={metrics.peak_cross_range_offset_m:.3f} m",
        fontsize=11,
    )
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare hardware ISAR data with simulation results.",
    )
    parser.add_argument("hw_npz", type=Path, help="Hardware recording .npz")
    parser.add_argument("sim_npz", type=Path, help="Simulation results .npz")
    parser.add_argument("--dynamic-range-db", type=float, default=35.0)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    hw_data = load_hardware_data(args.hw_npz)
    sim_data = dict(np.load(args.sim_npz, allow_pickle=True))

    output_dir = args.output_dir or args.hw_npz.parent / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get images — prefer coherent sum if available, else max projection
    sim_key = "mimo_coherent_sum_db" if "mimo_coherent_sum_db" in sim_data else "mimo_max_projection_db"
    sim_image_db = np.asarray(sim_data[sim_key])

    if "range_profiles" in hw_data and hw_data["range_profiles"].ndim == 4:
        # Pre-processed MIMO hardware data
        hw_rp = np.asarray(hw_data["range_profiles"])
        hw_images = np.zeros_like(hw_rp)
        for tx in range(hw_rp.shape[0]):
            for rx in range(hw_rp.shape[1]):
                hw_images[tx, rx] = range_doppler_image(hw_rp[tx, rx])
        hw_image = np.sum(hw_images, axis=(0, 1))
    elif "raw_iq" in hw_data:
        # Raw IQ from monostatic or single-channel hardware capture
        hw_rp, hw_range_axis = process_hardware_range_profiles(
            np.asarray(hw_data["raw_iq"]),
            float(hw_data["carrier_hz"]),
            float(hw_data["bandwidth_hz"]),
            float(hw_data["chirp_duration_s"]),
            float(hw_data["sample_rate_hz"]),
        )
        hw_image = range_doppler_image(hw_rp)
    else:
        raise ValueError("Hardware .npz must contain 'range_profiles' (4D) or 'raw_iq' (2D).")

    sim_range = np.asarray(sim_data["range_axis_m"])
    sim_cross = np.asarray(sim_data["cross_range_axis_m"])

    # Convert sim_image_db back to complex for comparison (approx — use channel_image if available)
    if "channel_image" in sim_data:
        sim_channel = np.asarray(sim_data["channel_image"])
        sim_image = np.sum(sim_channel, axis=(0, 1))
    else:
        # Fallback: use magnitude from dB image
        sim_image = 10.0 ** (sim_image_db / 20.0)

    # Ensure same shape (crop to common size)
    min_rows = min(sim_image.shape[0], hw_image.shape[0])
    min_cols = min(sim_image.shape[1], hw_image.shape[1])
    sim_image = sim_image[:min_rows, :min_cols]
    hw_image = hw_image[:min_rows, :min_cols]
    sim_range = sim_range[:min_cols]
    sim_cross = sim_cross[:min_rows]

    metrics = compare_images(sim_image, hw_image, sim_range, sim_cross)

    # Save results
    metrics_dict = asdict(metrics)
    metrics_path = output_dir / "comparison_metrics.json"
    metrics_path.write_text(json.dumps(metrics_dict, indent=2), encoding="utf-8")
    print(f"saved_metrics: {metrics_path}")

    for key, val in metrics_dict.items():
        print(f"  {key}: {val}")

    save_comparison_figure(
        output_dir / "comparison.png",
        sim_image,
        hw_image,
        sim_range,
        sim_cross,
        metrics,
        dynamic_range_db=args.dynamic_range_db,
        title=f"{args.hw_npz.stem} vs {args.sim_npz.stem}",
    )
    print(f"saved_figure: {output_dir / 'comparison.png'}")


if __name__ == "__main__":
    main()
