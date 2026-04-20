from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from radar_common import (
    C,
    aperture_angles,
    axis_vector,
    bistatic_scatterer_response,
    centered_linear_positions,
    crop_range_window,
    cross_range_axis,
    monostatic_radar_position,
    range_doppler_image,
    rotate_scatterers,
    virtual_array_positions,
)


RANGE_WINDOWS = {
    "none": lambda n: np.ones(n, dtype=np.float64),
    "hann": np.hanning,
    "hamming": np.hamming,
    "blackman": np.blackman,
}


@dataclass
class FmcwMimoTdmConfig:
    carrier_hz: float
    bandwidth_hz: float
    chirp_duration_s: float
    sample_rate_hz: float
    range_fft_size: int
    prf_hz: float
    pulses_per_tx: int
    angle_span_deg: float
    stand_off_m: float
    scatterer_spacing_m: float
    dynamic_range_db: float
    radar_axis: str
    rotation_axis: str
    array_axis: str
    tx_spacing_m: float
    rx_spacing_m: float
    tx_count: int
    rx_count: int
    range_window: str = "none"


def reference_chirp(config: FmcwMimoTdmConfig) -> tuple[np.ndarray, np.ndarray]:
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


def build_array_geometry(config: FmcwMimoTdmConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    radar_center = monostatic_radar_position(config.stand_off_m, config.radar_axis)
    tx_positions = centered_linear_positions(
        radar_center,
        config.tx_count,
        config.tx_spacing_m,
        config.array_axis,
    )
    rx_positions = centered_linear_positions(
        radar_center,
        config.rx_count,
        config.rx_spacing_m,
        config.array_axis,
    )
    return tx_positions, rx_positions, virtual_array_positions(tx_positions, rx_positions)


def effective_prf_per_tx(config: FmcwMimoTdmConfig) -> float:
    return config.prf_hz / max(config.tx_count, 1)


def synthesize_mimo_tdm_profiles(
    points: np.ndarray,
    normals: np.ndarray,
    area_weights: np.ndarray,
    tx_positions: np.ndarray,
    rx_positions: np.ndarray,
    config: FmcwMimoTdmConfig,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    wavelength = C / config.carrier_hz
    chirp_slope = config.bandwidth_hz / config.chirp_duration_s
    fast_time, chirp = reference_chirp(config)

    tx_count = tx_positions.shape[0]
    rx_count = rx_positions.shape[0]
    total_pulses = config.pulses_per_tx * tx_count
    total_angles = aperture_angles(config.angle_span_deg, total_pulses)
    angles_per_tx = np.zeros((tx_count, config.pulses_per_tx), dtype=np.float64)
    active_tx_per_pulse = np.arange(total_pulses, dtype=np.int64) % tx_count

    target_radius = float(np.linalg.norm(points, axis=1).max())
    range_margin = 12.0 * (C / (2.0 * config.bandwidth_hz))
    max_effective_range = 0.5 * (
        np.linalg.norm(tx_positions, axis=1).max() + np.linalg.norm(rx_positions, axis=1).max()
    ) + target_radius + range_margin
    max_beat_frequency = chirp_slope * (2.0 * max_effective_range / C)
    nyquist_frequency = 0.5 * config.sample_rate_hz
    if max_beat_frequency >= nyquist_frequency:
        raise ValueError(
            "Beat frequency exceeds Nyquist. Increase sample rate or chirp duration. "
            f"max_beat={max_beat_frequency / 1e6:.3f} MHz, nyquist={nyquist_frequency / 1e6:.3f} MHz"
        )

    frequency_bin_hz = config.sample_rate_hz / config.range_fft_size
    positive_bin_count = config.range_fft_size // 2
    deramped_spectra = np.zeros(
        (tx_count, rx_count, config.pulses_per_tx, config.range_fft_size),
        dtype=np.complex128,
    )

    tx_pulse_counters = np.zeros(tx_count, dtype=np.int64)
    for pulse_index, angle in enumerate(total_angles):
        active_tx = int(active_tx_per_pulse[pulse_index])
        tx_pulse_index = int(tx_pulse_counters[active_tx])
        tx_pulse_counters[active_tx] += 1
        angles_per_tx[active_tx, tx_pulse_index] = angle

        rotated_points, rotated_normals = rotate_scatterers(
            points,
            normals,
            config.rotation_axis,
            float(angle),
        )
        tx_position = tx_positions[active_tx]
        for rx_index, rx_position in enumerate(rx_positions):
            total_path, _, amplitudes = bistatic_scatterer_response(
                rotated_points,
                rotated_normals,
                area_weights,
                tx_position,
                rx_position,
            )

            tau = total_path / C
            beat_frequencies = chirp_slope * tau
            phases = np.exp(
                -1j * 2.0 * np.pi * config.carrier_hz * tau
                + 1j * np.pi * chirp_slope * tau**2
            )
            contributions = amplitudes * phases

            floating_bins = beat_frequencies / frequency_bin_hz
            left_bins = np.floor(floating_bins).astype(np.int64)
            fractions = floating_bins - left_bins
            valid = (left_bins >= 0) & (left_bins + 1 < positive_bin_count) & (amplitudes > 0.0)

            left_bins = left_bins[valid]
            fractions = fractions[valid]
            valid_contributions = contributions[valid]

            np.add.at(
                deramped_spectra[active_tx, rx_index, tx_pulse_index],
                left_bins,
                valid_contributions * (1.0 - fractions),
            )
            np.add.at(
                deramped_spectra[active_tx, rx_index, tx_pulse_index],
                left_bins + 1,
                valid_contributions * fractions,
            )

    beat_signals = np.fft.ifft(deramped_spectra, axis=-1)

    if config.range_window != "none":
        window_fn = RANGE_WINDOWS.get(config.range_window, RANGE_WINDOWS["hann"])
        sample_count = int(round(config.chirp_duration_s * config.sample_rate_hz))
        range_window = np.zeros(config.range_fft_size, dtype=np.float64)
        range_window[:sample_count] = window_fn(sample_count)
        windowed_beat = beat_signals * range_window[None, None, None, :]
        range_profiles = np.fft.fft(windowed_beat, axis=-1)[..., :positive_bin_count]
    else:
        range_profiles = np.fft.fft(beat_signals, axis=-1)[..., :positive_bin_count]
    absolute_range_axis = (
        np.arange(positive_bin_count, dtype=np.float64) * frequency_bin_hz * C / (2.0 * chirp_slope)
    )
    relative_range_axis = absolute_range_axis - config.stand_off_m

    return (
        beat_signals,
        range_profiles,
        relative_range_axis,
        total_angles,
        angles_per_tx,
        active_tx_per_pulse,
        chirp,
        fast_time,
        wavelength,
    )


def mimo_channel_images(range_profiles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tx_count, rx_count, pulse_count, range_bin_count = range_profiles.shape
    image = np.zeros((tx_count, rx_count, pulse_count, range_bin_count), dtype=np.complex128)
    image_db = np.zeros_like(image.real, dtype=np.float64)

    for tx_index in range(tx_count):
        for rx_index in range(rx_count):
            channel_image = range_doppler_image(range_profiles[tx_index, rx_index])
            image[tx_index, rx_index] = channel_image
            magnitude = np.abs(channel_image)
            peak = max(float(np.max(magnitude)), 1e-12)
            image_db[tx_index, rx_index] = 20.0 * np.log10(np.maximum(magnitude / peak, 1e-12))

    return image, image_db


def mimo_max_projection_image_db(channel_image: np.ndarray) -> np.ndarray:
    max_magnitude = np.max(np.abs(channel_image), axis=(0, 1))
    peak = max(float(np.max(max_magnitude)), 1e-12)
    return 20.0 * np.log10(np.maximum(max_magnitude / peak, 1e-12))


def mimo_coherent_sum(channel_image: np.ndarray) -> np.ndarray:
    """Coherent summation across all MIMO virtual channels."""
    return np.sum(channel_image, axis=(0, 1))


def mimo_coherent_sum_image_db(channel_image: np.ndarray) -> np.ndarray:
    combined = mimo_coherent_sum(channel_image)
    magnitude = np.abs(combined)
    peak = max(float(np.max(magnitude)), 1e-12)
    return 20.0 * np.log10(np.maximum(magnitude / peak, 1e-12))


def simulate_mimo_tdm_scene_with_positions(
    points: np.ndarray,
    normals: np.ndarray,
    area_weights: np.ndarray,
    tx_positions: np.ndarray,
    rx_positions: np.ndarray,
    config: FmcwMimoTdmConfig,
) -> dict[str, np.ndarray | float]:
    tx_positions = np.asarray(tx_positions, dtype=np.float64)
    rx_positions = np.asarray(rx_positions, dtype=np.float64)
    if tx_positions.ndim != 2 or tx_positions.shape[1] != 3:
        raise ValueError("tx_positions must have shape [tx_count, 3].")
    if rx_positions.ndim != 2 or rx_positions.shape[1] != 3:
        raise ValueError("rx_positions must have shape [rx_count, 3].")
    if tx_positions.shape[0] != config.tx_count:
        raise ValueError("tx_positions count does not match config.tx_count.")
    if rx_positions.shape[0] != config.rx_count:
        raise ValueError("rx_positions count does not match config.rx_count.")

    virtual_positions_xyz = virtual_array_positions(tx_positions, rx_positions)
    (
        beat_signals,
        range_profiles,
        range_axis,
        total_angles,
        angles_per_tx,
        active_tx_per_pulse,
        chirp,
        fast_time,
        wavelength,
    ) = synthesize_mimo_tdm_profiles(
        points,
        normals,
        area_weights,
        tx_positions,
        rx_positions,
        config,
    )
    channel_image, channel_image_db = mimo_channel_images(range_profiles)
    effective_prf_hz = effective_prf_per_tx(config)
    cross_axis = cross_range_axis(
        effective_prf_hz,
        config.pulses_per_tx,
        config.angle_span_deg,
        wavelength,
    )

    chirp_slope = config.bandwidth_hz / config.chirp_duration_s
    range_bin_spacing = C * config.sample_rate_hz / (2.0 * chirp_slope * config.range_fft_size)

    return {
        "fast_time_s": fast_time,
        "reference_chirp": chirp,
        "beat_signals": beat_signals,
        "range_profiles": range_profiles,
        "range_axis_m": range_axis,
        "cross_range_axis_m": cross_axis,
        "channel_image": channel_image,
        "channel_image_db": channel_image_db,
        "mimo_max_projection_db": mimo_max_projection_image_db(channel_image),
        "mimo_coherent_sum_db": mimo_coherent_sum_image_db(channel_image),
        "total_angles_rad": total_angles,
        "angles_per_tx_rad": angles_per_tx,
        "active_tx_per_pulse": active_tx_per_pulse,
        "tx_positions_m": tx_positions,
        "rx_positions_m": rx_positions,
        "virtual_positions_m": virtual_positions_xyz,
        "wavelength_m": wavelength,
        "effective_prf_per_tx_hz": effective_prf_hz,
        "chirp_slope_hz_per_s": chirp_slope,
        "range_bin_spacing_m": range_bin_spacing,
    }


def simulate_mimo_tdm_scene(
    points: np.ndarray,
    normals: np.ndarray,
    area_weights: np.ndarray,
    config: FmcwMimoTdmConfig,
) -> dict[str, np.ndarray | float]:
    tx_positions, rx_positions, _ = build_array_geometry(config)
    return simulate_mimo_tdm_scene_with_positions(
        points,
        normals,
        area_weights,
        tx_positions,
        rx_positions,
        config,
    )


def default_output_prefix(stem_label: str, suffix: str) -> Path:
    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir.parent / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = str(stem_label).replace(" ", "_").replace(".", "_").lower()
    return output_dir / f"{safe_stem}_{suffix}"


def save_mimo_figure(
    output_path: Path,
    points: np.ndarray,
    channel_image_db: np.ndarray,
    channel_image: np.ndarray,
    range_axis: np.ndarray,
    cross_axis: np.ndarray,
    tx_positions: np.ndarray,
    rx_positions: np.ndarray,
    virtual_positions_xyz: np.ndarray,
    config: FmcwMimoTdmConfig,
    figure_title: str,
) -> None:
    max_projection = mimo_max_projection_image_db(channel_image)
    coherent_sum_projection = mimo_coherent_sum_image_db(channel_image)
    occupied_columns = np.where(
        np.max(max_projection, axis=0) > -min(80.0, config.dynamic_range_db + 20.0)
    )[0]
    start = 0 if occupied_columns.size == 0 else max(int(occupied_columns[0]) - 4, 0)
    stop = (
        channel_image_db.shape[-1]
        if occupied_columns.size == 0
        else min(int(occupied_columns[-1]) + 5, channel_image_db.shape[-1])
    )
    cropped_max, cropped_range_axis = crop_range_window(max_projection, range_axis, config.dynamic_range_db)
    cropped_coherent, _ = crop_range_window(coherent_sum_projection, range_axis, config.dynamic_range_db)

    grid_cols = max(4, config.rx_count)
    grid_rows = 1 + config.tx_count
    figure, axes = plt.subplots(
        grid_rows,
        grid_cols,
        figsize=(4.8 * grid_cols, 3.6 * grid_rows),
        constrained_layout=True,
    )

    axes[0, 0].scatter(points[:, 0], points[:, 2], s=3.0, alpha=0.7, linewidths=0.0)
    axes[0, 0].set_title("Model projection (x-z)")
    axes[0, 0].set_xlabel("x [m]")
    axes[0, 0].set_ylabel("z [m]")
    axes[0, 0].set_aspect("equal")
    axes[0, 0].grid(True, alpha=0.2)

    array_axis_unit = axis_vector(config.array_axis)
    array_center = 0.5 * (tx_positions.mean(axis=0) + rx_positions.mean(axis=0))
    tx_offsets = (tx_positions - array_center) @ array_axis_unit
    rx_offsets = (rx_positions - array_center) @ array_axis_unit
    virtual_offsets = (virtual_positions_xyz.reshape(-1, 3) - array_center) @ array_axis_unit

    axes[0, 1].scatter(tx_offsets, np.full_like(tx_offsets, 1.0), marker="^", s=110, label="Tx")
    axes[0, 1].scatter(rx_offsets, np.full_like(rx_offsets, -1.0), marker="v", s=110, label="Rx")
    axes[0, 1].scatter(virtual_offsets, np.zeros_like(virtual_offsets), marker="o", s=60, label="Virtual")
    axes[0, 1].axhline(0.0, color="0.75", linewidth=1.0)
    axes[0, 1].set_title(f"Array geometry {config.tx_count}x{config.rx_count}")
    axes[0, 1].set_xlabel(f"Offset along {config.array_axis} [m]")
    axes[0, 1].set_yticks([-1.0, 0.0, 1.0], labels=["Rx", "Virtual", "Tx"])
    axes[0, 1].grid(True, alpha=0.2)
    axes[0, 1].legend(loc="upper right")

    extent = [cropped_range_axis[0], cropped_range_axis[-1], cross_axis[0], cross_axis[-1]]
    axes[0, 2].imshow(
        cropped_max,
        extent=extent,
        aspect="auto",
        origin="lower",
        cmap="magma",
        vmin=-config.dynamic_range_db,
        vmax=0.0,
    )
    axes[0, 2].set_title("MIMO max projection")
    axes[0, 2].set_xlabel("Relative range [m]")
    axes[0, 2].set_ylabel("Cross-range [m]")

    axes[0, 3].imshow(
        cropped_coherent,
        extent=extent,
        aspect="auto",
        origin="lower",
        cmap="magma",
        vmin=-config.dynamic_range_db,
        vmax=0.0,
    )
    axes[0, 3].set_title("MIMO coherent sum")
    axes[0, 3].set_xlabel("Relative range [m]")
    axes[0, 3].set_ylabel("Cross-range [m]")

    for column_index in range(4, grid_cols):
        axes[0, column_index].axis("off")

    for tx_index in range(config.tx_count):
        for rx_index in range(config.rx_count):
            axis = axes[1 + tx_index, rx_index]
            channel_cropped = channel_image_db[tx_index, rx_index, :, start:stop]
            axis.imshow(
                channel_cropped,
                extent=extent,
                aspect="auto",
                origin="lower",
                cmap="magma",
                vmin=-config.dynamic_range_db,
                vmax=0.0,
            )
            axis.set_title(f"Tx{tx_index + 1} - Rx{rx_index + 1}")
            axis.set_xlabel("Relative range [m]")
            axis.set_ylabel("Cross-range [m]")

        for column_index in range(config.rx_count, grid_cols):
            axes[1 + tx_index, column_index].axis("off")

    figure.suptitle(figure_title)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)