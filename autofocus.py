"""Autofocus algorithms for ISAR / SAR range-Doppler images.

Implements two algorithms:
1. Phase Gradient Autofocus (PGA) — iterative, standard for ISAR
2. Minimum Entropy Autofocus — optimization-based single-criterion

Both operate on range-compressed slow-time data (range profiles).
They estimate and correct per-pulse phase errors that arise from
uncompensated translational motion.

Usage
-----
    from autofocus import pga, minimum_entropy_autofocus

    # PGA
    corrected_profiles, phase_history = pga(range_profiles, iterations=10)

    # Minimum Entropy
    corrected_profiles, phase_history = minimum_entropy_autofocus(range_profiles,
                                                                    iterations=30)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from radar_common import range_doppler_image


# ---------------------------------------------------------------------------
# Phase Gradient Autofocus (PGA)
# ---------------------------------------------------------------------------


def _circular_shift_to_center(profiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shift each range line so its peak is at the center bin.

    Parameters
    ----------
    profiles : ndarray [pulses, range_bins]
        Range-compressed data.

    Returns
    -------
    shifted : ndarray [pulses, range_bins]
    shifts : ndarray [pulses] (integer bin shifts applied)
    """
    pulse_count, range_bins = profiles.shape
    center = range_bins // 2
    magnitudes = np.abs(profiles)
    peak_bins = np.argmax(magnitudes, axis=1)
    shifts = center - peak_bins

    shifted = np.zeros_like(profiles)
    for idx in range(pulse_count):
        shifted[idx] = np.roll(profiles[idx], int(shifts[idx]))
    return shifted, shifts


def _window_around_peak(profiles: np.ndarray, fraction: float = 0.5) -> np.ndarray:
    """Apply a rectangular window around the central peak region.

    Parameters
    ----------
    profiles : ndarray [pulses, range_bins]
    fraction : float
        Fraction of the range extent to keep (centered).
    """
    _, range_bins = profiles.shape
    half_width = max(int(range_bins * fraction * 0.5), 1)
    center = range_bins // 2
    window = np.zeros(range_bins, dtype=np.float64)
    window[center - half_width : center + half_width] = 1.0
    return profiles * window[None, :]


def _phase_gradient(profiles: np.ndarray) -> np.ndarray:
    """Estimate phase gradient across slow-time for each range bin.

    Uses the conjugate-product estimator:
        dφ[k] = angle( Σ_r  s[k,r] · conj(s[k-1,r]) )

    Returns
    -------
    gradient : ndarray [pulses]
        Estimated phase derivative per pulse.
    """
    pulse_count = profiles.shape[0]
    gradient = np.zeros(pulse_count, dtype=np.float64)

    product = np.sum(profiles[1:] * np.conj(profiles[:-1]), axis=1)
    gradient[1:] = np.angle(product)
    gradient[0] = gradient[1]
    return gradient


def pga(
    range_profiles: np.ndarray,
    iterations: int = 10,
    window_fraction: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Phase Gradient Autofocus.

    Parameters
    ----------
    range_profiles : ndarray [pulses, range_bins]
        Complex range-compressed slow-time data.
    iterations : int
        Number of PGA iterations.
    window_fraction : float
        Fraction of range extent to use for gradient estimation.

    Returns
    -------
    corrected : ndarray [pulses, range_bins]
    cumulative_phase : ndarray [pulses]
        Total estimated phase error (for diagnostics).
    """
    profiles = range_profiles.copy().astype(np.complex128)
    cumulative_phase = np.zeros(profiles.shape[0], dtype=np.float64)

    for _ in range(iterations):
        shifted, _ = _circular_shift_to_center(profiles)
        windowed = _window_around_peak(shifted, fraction=window_fraction)
        gradient = _phase_gradient(windowed)
        phase_error = np.cumsum(gradient)
        phase_error -= phase_error.mean()

        correction = np.exp(-1j * phase_error)
        profiles *= correction[:, None]
        cumulative_phase += phase_error

    return profiles, cumulative_phase


# ---------------------------------------------------------------------------
# Minimum Entropy Autofocus
# ---------------------------------------------------------------------------


def _image_entropy(image: np.ndarray) -> float:
    """Shannon entropy of normalized image intensity."""
    intensity = np.abs(image.ravel()) ** 2
    total = float(np.sum(intensity))
    if total <= 0.0:
        return 0.0
    p = intensity / total
    p = p[p > 0]
    return -float(np.sum(p * np.log(p)))


def minimum_entropy_autofocus(
    range_profiles: np.ndarray,
    iterations: int = 30,
    learning_rate: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Minimum Entropy Autofocus via gradient descent on image entropy.

    Parameters
    ----------
    range_profiles : ndarray [pulses, range_bins]
        Complex range-compressed slow-time data.
    iterations : int
        Number of optimisation steps.
    learning_rate : float
        Step size for phase updates.

    Returns
    -------
    corrected : ndarray [pulses, range_bins]
    phase_history : ndarray [pulses]
        Estimated phase error.
    """
    profiles = range_profiles.copy().astype(np.complex128)
    pulse_count = profiles.shape[0]
    phase = np.zeros(pulse_count, dtype=np.float64)

    for _ in range(iterations):
        image = np.fft.fft(profiles, axis=0)
        intensity = np.abs(image) ** 2
        total_power = np.sum(intensity) + 1e-30
        log_intensity = np.log(intensity + 1e-30)

        # Gradient of entropy w.r.t. phase of each pulse
        # dH/dφ_k = -2 * Im{ Σ_r  conj(S_k,r) * image_k,r * (1 + log(|S_k,r|^2)) / P }
        weight = (1.0 + log_intensity) / total_power
        grad_complex = np.fft.ifft(image * weight, axis=0)
        gradient = -2.0 * np.imag(np.sum(np.conj(profiles) * grad_complex, axis=1))
        gradient -= gradient.mean()

        phase_update = learning_rate * gradient
        phase += phase_update
        profiles *= np.exp(-1j * phase_update)[:, None]

    return profiles, phase


# ---------------------------------------------------------------------------
# MIMO wrapper: apply autofocus per-channel then combine
# ---------------------------------------------------------------------------


def autofocus_mimo_channels(
    range_profiles_4d: np.ndarray,
    method: str = "pga",
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply autofocus to each (tx, rx) channel independently.

    Parameters
    ----------
    range_profiles_4d : ndarray [tx, rx, pulses, range_bins]
    method : 'pga' or 'min_entropy'

    Returns
    -------
    corrected_profiles : ndarray [tx, rx, pulses, range_bins]
    phase_errors : ndarray [tx, rx, pulses]
    """
    tx_count, rx_count, pulse_count, range_bins = range_profiles_4d.shape
    corrected = np.zeros_like(range_profiles_4d)
    phase_errors = np.zeros((tx_count, rx_count, pulse_count), dtype=np.float64)

    af_func = pga if method == "pga" else minimum_entropy_autofocus

    for tx_idx in range(tx_count):
        for rx_idx in range(rx_count):
            corrected[tx_idx, rx_idx], phase_errors[tx_idx, rx_idx] = af_func(
                range_profiles_4d[tx_idx, rx_idx], **kwargs,
            )

    return corrected, phase_errors


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply autofocus to saved simulation results (.npz).",
    )
    parser.add_argument("input_npz", type=Path, help="Saved simulation .npz")
    parser.add_argument("--method", choices=["pga", "min_entropy"], default="pga")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--output-npz", type=Path, default=None)
    args = parser.parse_args()

    data = dict(np.load(args.input_npz, allow_pickle=True))
    range_profiles = np.asarray(data["range_profiles"])

    af_kwargs = {"iterations": args.iterations}
    corrected, phase_errors = autofocus_mimo_channels(
        range_profiles, method=args.method, **af_kwargs,
    )

    output_path = args.output_npz or args.input_npz.with_name(
        f"{args.input_npz.stem}_af_{args.method}.npz"
    )

    save_data = dict(data)
    save_data["range_profiles"] = corrected
    save_data["autofocus_phase_errors"] = phase_errors
    save_data["autofocus_method"] = args.method
    np.savez_compressed(output_path, **save_data)
    print(f"saved: {output_path}")
    print(f"method: {args.method}")
    print(f"max_phase_error_rad: {float(np.max(np.abs(phase_errors))):.4f}")


if __name__ == "__main__":
    main()
