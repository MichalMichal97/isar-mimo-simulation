from __future__ import annotations

import math

import numpy as np

from radar_common import axis_vector


def normalized_db(magnitude: np.ndarray) -> np.ndarray:
    peak = max(float(np.max(magnitude)), 1e-12)
    return 20.0 * np.log10(np.maximum(magnitude / peak, 1e-12))


def axis_spacing(axis: np.ndarray) -> float:
    if axis.size < 2:
        return 0.0
    return float(np.median(np.abs(np.diff(axis))))


def strongest_peak_bins(values: np.ndarray, peak_count: int, exclusion_bins: int) -> list[int]:
    working = values.astype(np.float64).copy()
    peak_bins: list[int] = []
    for _ in range(peak_count):
        index = int(np.argmax(working))
        if not np.isfinite(working[index]) or working[index] <= 0.0:
            break
        peak_bins.append(index)
        left = max(index - exclusion_bins, 0)
        right = min(index + exclusion_bins + 1, working.size)
        working[left:right] = -np.inf
    return sorted(peak_bins)


def peak_location(image_db: np.ndarray, range_axis: np.ndarray, cross_axis: np.ndarray) -> tuple[float, float]:
    row_index, column_index = np.unravel_index(np.argmax(image_db), image_db.shape)
    return float(range_axis[column_index]), float(cross_axis[row_index])


def threshold_extent(
    image_db: np.ndarray,
    range_axis: np.ndarray,
    cross_axis: np.ndarray,
    threshold_db: float,
) -> tuple[float, float]:
    active = image_db >= threshold_db
    if not np.any(active):
        return 0.0, 0.0

    row_indices, column_indices = np.where(active)
    range_extent = float(range_axis[column_indices.max()] - range_axis[column_indices.min()])
    cross_extent = float(cross_axis[row_indices.max()] - cross_axis[row_indices.min()])
    return abs(range_extent), abs(cross_extent)


def occupied_pixel_count(image_db: np.ndarray, threshold_db: float) -> int:
    return int(np.count_nonzero(image_db >= threshold_db))


def width_around_peak(
    profile_db: np.ndarray,
    axis: np.ndarray,
    peak_index: int,
    threshold_db: float,
) -> float:
    if profile_db.size == 0:
        return 0.0

    cutoff_db = float(profile_db[peak_index] + threshold_db)
    left_index = peak_index
    right_index = peak_index

    while left_index > 0 and profile_db[left_index - 1] >= cutoff_db:
        left_index -= 1
    while right_index < profile_db.size - 1 and profile_db[right_index + 1] >= cutoff_db:
        right_index += 1

    width = abs(float(axis[right_index] - axis[left_index]))
    if width == 0.0 and axis.size >= 2:
        width = abs(float(axis[1] - axis[0]))
    return width


def background_median_db(image_db: np.ndarray, trim_fraction: float = 0.01) -> float:
    flat = np.sort(image_db.ravel())
    if flat.size == 0:
        return 0.0

    retained_count = max(int(math.ceil(flat.size * (1.0 - trim_fraction))), 1)
    background = flat[:retained_count]
    return float(np.median(background))


def peak_sidelobe_ratio_db(
    image_db: np.ndarray,
    peak_row: int,
    peak_col: int,
    guard_rows: int = 2,
    guard_cols: int = 2,
) -> float:
    mask = np.ones(image_db.shape, dtype=bool)
    row_start = max(peak_row - guard_rows, 0)
    row_stop = min(peak_row + guard_rows + 1, image_db.shape[0])
    col_start = max(peak_col - guard_cols, 0)
    col_stop = min(peak_col + guard_cols + 1, image_db.shape[1])
    mask[row_start:row_stop, col_start:col_stop] = False
    if not np.any(mask):
        return 0.0

    highest_sidelobe_db = float(np.max(image_db[mask]))
    return abs(highest_sidelobe_db)


def integrated_sidelobe_ratio_db(
    image_magnitude: np.ndarray,
    peak_row: int,
    peak_col: int,
    guard_rows: int = 2,
    guard_cols: int = 2,
) -> float:
    power = np.square(np.abs(image_magnitude.astype(np.float64)))
    mask = np.ones(power.shape, dtype=bool)
    row_start = max(peak_row - guard_rows, 0)
    row_stop = min(peak_row + guard_rows + 1, power.shape[0])
    col_start = max(peak_col - guard_cols, 0)
    col_stop = min(peak_col + guard_cols + 1, power.shape[1])
    mask[row_start:row_stop, col_start:col_stop] = False

    mainlobe_power = float(np.sum(power[~mask]))
    sidelobe_power = float(np.sum(power[mask]))
    if mainlobe_power <= 0.0:
        return 0.0

    return 10.0 * math.log10(max(sidelobe_power, 1e-12) / mainlobe_power)


def _unique_sorted_offsets(
    positions: np.ndarray,
    axis_name: str,
    reference_center: np.ndarray,
) -> np.ndarray:
    offsets = (positions - reference_center[None, :]) @ axis_vector(axis_name)
    rounded_offsets = np.round(offsets.astype(np.float64), decimals=9)
    return np.unique(rounded_offsets)


def _spacing_statistics(offsets: np.ndarray) -> tuple[float, float, float]:
    if offsets.size < 2:
        return 0.0, 0.0, 0.0

    diffs = np.diff(offsets.astype(np.float64))
    diffs = diffs[np.abs(diffs) > 1e-9]
    span = abs(float(offsets[-1] - offsets[0]))
    if diffs.size == 0:
        return 0.0, 0.0, span

    absolute_diffs = np.abs(diffs)
    return float(np.min(absolute_diffs)), float(np.mean(absolute_diffs)), span


def summarize_mimo_scene(
    results: dict[str, np.ndarray | float],
    config: object,
    scatterer_count: int | None = None,
) -> dict[str, float | int]:
    image_db = np.asarray(results["mimo_max_projection_db"], dtype=np.float64)
    image_magnitude = np.max(np.abs(np.asarray(results["channel_image"])), axis=(0, 1))
    range_axis = np.asarray(results["range_axis_m"], dtype=np.float64)
    cross_axis = np.asarray(results["cross_range_axis_m"], dtype=np.float64)
    tx_positions = np.asarray(results["tx_positions_m"], dtype=np.float64)
    rx_positions = np.asarray(results["rx_positions_m"], dtype=np.float64)
    virtual_positions = np.asarray(results["virtual_positions_m"], dtype=np.float64).reshape(-1, 3)

    coherent_image_db = np.asarray(results["mimo_coherent_sum_db"], dtype=np.float64)
    coherent_magnitude = np.abs(np.sum(np.asarray(results["channel_image"]), axis=(0, 1)))

    peak_row, peak_col = np.unravel_index(np.argmax(image_magnitude), image_magnitude.shape)
    range_profile_db = image_db[peak_row]
    cross_profile_db = image_db[:, peak_col]
    peak_range_m = float(range_axis[peak_col])
    peak_cross_range_m = float(cross_axis[peak_row])

    array_center = 0.5 * (tx_positions.mean(axis=0) + rx_positions.mean(axis=0))
    array_axis_name = str(getattr(config, "array_axis", "z"))
    tx_offsets = _unique_sorted_offsets(tx_positions, array_axis_name, array_center)
    rx_offsets = _unique_sorted_offsets(rx_positions, array_axis_name, array_center)
    virtual_offsets = _unique_sorted_offsets(virtual_positions, array_axis_name, array_center)

    tx_spacing_min_m, tx_spacing_mean_m, tx_aperture_span_m = _spacing_statistics(tx_offsets)
    rx_spacing_min_m, rx_spacing_mean_m, rx_aperture_span_m = _spacing_statistics(rx_offsets)
    virtual_spacing_min_m, virtual_spacing_mean_m, virtual_aperture_span_m = _spacing_statistics(virtual_offsets)

    background_median = background_median_db(image_db)
    tx_count = int(tx_positions.shape[0])
    rx_count = int(rx_positions.shape[0])
    channel_count = int(tx_count * rx_count)
    unique_virtual_count = int(virtual_offsets.size)
    metrics: dict[str, float | int] = {
        "tx_count": tx_count,
        "rx_count": rx_count,
        "channel_count": channel_count,
        "unique_virtual_count": unique_virtual_count,
        "tx_spacing_m": float(getattr(config, "tx_spacing_m", tx_spacing_mean_m)),
        "rx_spacing_m": float(getattr(config, "rx_spacing_m", rx_spacing_mean_m)),
        "tx_spacing_min_m": tx_spacing_min_m,
        "tx_spacing_mean_m": tx_spacing_mean_m,
        "rx_spacing_min_m": rx_spacing_min_m,
        "rx_spacing_mean_m": rx_spacing_mean_m,
        "tx_aperture_span_m": tx_aperture_span_m,
        "rx_aperture_span_m": rx_aperture_span_m,
        "virtual_aperture_span_m": virtual_aperture_span_m,
        "virtual_spacing_min_m": virtual_spacing_min_m,
        "virtual_spacing_mean_m": virtual_spacing_mean_m,
        "virtual_fill_factor": float(unique_virtual_count / max(channel_count, 1)),
        "virtual_redundancy_factor": float(channel_count / max(unique_virtual_count, 1)),
        "effective_prf_per_tx_hz": float(results["effective_prf_per_tx_hz"]),
        "wavelength_m": float(results["wavelength_m"]),
        "nominal_range_resolution_m": float(299792458.0 / (2.0 * config.bandwidth_hz)),
        "range_bin_spacing_m": float(results["range_bin_spacing_m"]),
        "cross_range_bin_spacing_m": axis_spacing(cross_axis),
        "peak_range_m": peak_range_m,
        "peak_cross_range_m": peak_cross_range_m,
        "peak_row_index": int(peak_row),
        "peak_column_index": int(peak_col),
        "range_mainlobe_3db_m": width_around_peak(range_profile_db, range_axis, peak_col, threshold_db=-3.0),
        "cross_range_mainlobe_3db_m": width_around_peak(cross_profile_db, cross_axis, peak_row, threshold_db=-3.0),
        "range_extent_10db_m": threshold_extent(image_db, range_axis, cross_axis, threshold_db=-10.0)[0],
        "cross_range_extent_10db_m": threshold_extent(image_db, range_axis, cross_axis, threshold_db=-10.0)[1],
        "range_extent_20db_m": threshold_extent(image_db, range_axis, cross_axis, threshold_db=-20.0)[0],
        "cross_range_extent_20db_m": threshold_extent(image_db, range_axis, cross_axis, threshold_db=-20.0)[1],
        "occupied_pixels_10db": occupied_pixel_count(image_db, threshold_db=-10.0),
        "occupied_pixels_20db": occupied_pixel_count(image_db, threshold_db=-20.0),
        "pslr_db": peak_sidelobe_ratio_db(image_db, peak_row, peak_col),
        "islr_db": integrated_sidelobe_ratio_db(image_magnitude, peak_row, peak_col),
        "background_median_db": background_median,
        "contrast_db": abs(background_median),
    }

    # Coherent sum metrics
    coh_peak_row, coh_peak_col = np.unravel_index(np.argmax(coherent_magnitude), coherent_magnitude.shape)
    coh_range_profile_db = coherent_image_db[coh_peak_row]
    coh_cross_profile_db = coherent_image_db[:, coh_peak_col]
    metrics["coherent_range_mainlobe_3db_m"] = width_around_peak(coh_range_profile_db, range_axis, coh_peak_col, threshold_db=-3.0)
    metrics["coherent_cross_range_mainlobe_3db_m"] = width_around_peak(coh_cross_profile_db, cross_axis, coh_peak_row, threshold_db=-3.0)
    metrics["coherent_range_extent_20db_m"] = threshold_extent(coherent_image_db, range_axis, cross_axis, threshold_db=-20.0)[0]
    metrics["coherent_cross_range_extent_20db_m"] = threshold_extent(coherent_image_db, range_axis, cross_axis, threshold_db=-20.0)[1]
    metrics["coherent_pslr_db"] = peak_sidelobe_ratio_db(coherent_image_db, coh_peak_row, coh_peak_col)
    metrics["coherent_islr_db"] = integrated_sidelobe_ratio_db(coherent_magnitude, coh_peak_row, coh_peak_col)

    if scatterer_count is not None:
        metrics["scatterer_count"] = int(scatterer_count)
    return metrics