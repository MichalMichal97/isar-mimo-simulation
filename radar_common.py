from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


C = 299792458.0


def axis_vector(axis_name: str) -> np.ndarray:
    mapping = {
        "x": np.array([1.0, 0.0, 0.0]),
        "y": np.array([0.0, 1.0, 0.0]),
        "z": np.array([0.0, 0.0, 1.0]),
    }
    try:
        return mapping[axis_name]
    except KeyError as error:
        raise ValueError(f"Unsupported axis: {axis_name}") from error


def rotation_matrix(axis_name: str, angle_rad: float) -> np.ndarray:
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    if axis_name == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
    if axis_name == "y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    if axis_name == "z":
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    raise ValueError(f"Unsupported axis: {axis_name}")


def next_power_of_two(value: float) -> int:
    exponent = math.ceil(math.log2(max(value, 2.0)))
    return int(2**exponent)


def aperture_angles(angle_span_deg: float, pulse_count: int) -> np.ndarray:
    return np.linspace(
        -0.5 * math.radians(angle_span_deg),
        0.5 * math.radians(angle_span_deg),
        pulse_count,
    )


def centered_linear_positions(
    center_position: np.ndarray,
    element_count: int,
    spacing_m: float,
    axis_name: str,
) -> np.ndarray:
    if element_count <= 0:
        raise ValueError("element_count must be positive")

    offsets = (np.arange(element_count, dtype=np.float64) - 0.5 * (element_count - 1)) * spacing_m
    return center_position[None, :] + offsets[:, None] * axis_vector(axis_name)[None, :]


def virtual_array_positions(tx_positions: np.ndarray, rx_positions: np.ndarray) -> np.ndarray:
    return 0.5 * (tx_positions[:, None, :] + rx_positions[None, :, :])


def monostatic_radar_position(stand_off_m: float, radar_axis: str) -> np.ndarray:
    return axis_vector(radar_axis) * stand_off_m


def rotate_scatterers(
    points: np.ndarray,
    normals: np.ndarray,
    rotation_axis: str,
    angle_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    rotation = rotation_matrix(rotation_axis, float(angle_rad))
    return points @ rotation.T, normals @ rotation.T


def bistatic_scatterer_response(
    rotated_points: np.ndarray,
    rotated_normals: np.ndarray,
    area_weights: np.ndarray,
    tx_position: np.ndarray,
    rx_position: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vectors_to_tx = tx_position[None, :] - rotated_points
    vectors_to_rx = rx_position[None, :] - rotated_points

    tx_ranges = np.linalg.norm(vectors_to_tx, axis=1)
    rx_ranges = np.linalg.norm(vectors_to_rx, axis=1)

    tx_directions = vectors_to_tx / np.maximum(tx_ranges[:, None], 1e-12)
    rx_directions = vectors_to_rx / np.maximum(rx_ranges[:, None], 1e-12)

    tx_visibility = np.clip(np.sum(rotated_normals * tx_directions, axis=1), 0.0, None)
    rx_visibility = np.clip(np.sum(rotated_normals * rx_directions, axis=1), 0.0, None)
    visibility = np.sqrt(tx_visibility * rx_visibility)

    amplitudes = area_weights * visibility / np.maximum(tx_ranges * rx_ranges, 1.0)
    total_path = tx_ranges + rx_ranges
    effective_ranges = 0.5 * total_path
    return total_path, effective_ranges, amplitudes


def monostatic_scatterer_response(
    points: np.ndarray,
    normals: np.ndarray,
    area_weights: np.ndarray,
    radar_position: np.ndarray,
    rotation_axis: str,
    angle_rad: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rotated_points, rotated_normals = rotate_scatterers(points, normals, rotation_axis, angle_rad)
    _, ranges, amplitudes = bistatic_scatterer_response(
        rotated_points,
        rotated_normals,
        area_weights,
        radar_position,
        radar_position,
    )
    return rotated_points, ranges, amplitudes


def range_doppler_image(profiles: np.ndarray) -> np.ndarray:
    slow_time_window = np.hanning(profiles.shape[0])[:, None]
    return np.fft.fftshift(np.fft.fft(profiles * slow_time_window, axis=0), axes=0)


def cross_range_axis(
    prf_hz: float,
    pulse_count: int,
    angle_span_deg: float,
    wavelength: float,
) -> np.ndarray:
    slow_time_step = 1.0 / prf_hz
    cpi_duration = pulse_count * slow_time_step
    angular_rate = math.radians(angle_span_deg) / max(cpi_duration, 1e-12)
    doppler_axis = np.fft.fftshift(np.fft.fftfreq(pulse_count, d=slow_time_step))
    return wavelength * doppler_axis / max(2.0 * angular_rate, 1e-12)


def crop_range_window(
    image_db: np.ndarray,
    range_axis: np.ndarray,
    dynamic_range_db: float,
    pad_bins: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    threshold_db = -min(80.0, dynamic_range_db + 20.0)
    occupied_columns = np.where(np.max(image_db, axis=0) > threshold_db)[0]
    if occupied_columns.size == 0:
        return image_db, range_axis

    start = max(int(occupied_columns[0]) - pad_bins, 0)
    stop = min(int(occupied_columns[-1]) + pad_bins + 1, image_db.shape[1])
    return image_db[:, start:stop], range_axis[start:stop]


def save_isar_figure(
    output_path: Path,
    points: np.ndarray,
    image_db: np.ndarray,
    range_axis: np.ndarray,
    cross_axis: np.ndarray,
    dynamic_range_db: float,
    image_title: str,
    figure_title: str,
) -> None:
    cropped_image, cropped_range_axis = crop_range_window(image_db, range_axis, dynamic_range_db)

    figure, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)

    axes[0].scatter(points[:, 0], points[:, 2], s=2.5, alpha=0.65, linewidths=0.0)
    axes[0].set_title("Model projection (x-z)")
    axes[0].set_xlabel("x [m]")
    axes[0].set_ylabel("z [m]")
    axes[0].set_aspect("equal")
    axes[0].grid(True, alpha=0.2)

    extent = [cropped_range_axis[0], cropped_range_axis[-1], cross_axis[0], cross_axis[-1]]
    axes[1].imshow(
        cropped_image,
        extent=extent,
        aspect="auto",
        origin="lower",
        cmap="magma",
        vmin=-dynamic_range_db,
        vmax=0.0,
    )
    axes[1].set_title(image_title)
    axes[1].set_xlabel("Relative range [m]")
    axes[1].set_ylabel("Cross-range [m]")

    figure.suptitle(figure_title)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)