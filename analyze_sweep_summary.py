from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _parse_scalar(raw_value: str) -> object:
    value = raw_value.strip()
    if value == "":
        return ""

    try:
        if any(token in value for token in [".", "e", "E"]):
            return float(value)
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _normalize(values: np.ndarray, larger_is_better: bool) -> np.ndarray:
    if values.size == 0:
        return values

    min_value = float(np.min(values))
    max_value = float(np.max(values))
    if abs(max_value - min_value) <= 1e-12:
        return np.full(values.shape, 0.5, dtype=np.float64)

    if larger_is_better:
        return (values - min_value) / (max_value - min_value)
    return (max_value - values) / (max_value - min_value)


def _read_summary_rows(summary_csv_path: Path) -> list[dict[str, object]]:
    with summary_csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows: list[dict[str, object]] = []
        for row in reader:
            parsed = {key: _parse_scalar(value) for key, value in row.items()}
            parsed["summary_source"] = summary_csv_path.parent.name
            parsed["summary_csv_path"] = str(summary_csv_path)
            rows.append(parsed)
    return rows


def _derive_analysis_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    successful_rows = [row.copy() for row in rows if str(row.get("status", "")).lower() == "ok"]
    if not successful_rows:
        return []

    aperture = np.asarray([float(row.get("virtual_aperture_span_m", 0.0)) for row in successful_rows])
    pslr = np.asarray([float(row.get("pslr_db", 0.0)) for row in successful_rows])
    islr_rejection = np.asarray(
        [
            max(
                float(row.get("islr_db", 0.0)) - float(row.get("coherent_islr_db", row.get("islr_db", 0.0))),
                0.0,
            )
            for row in successful_rows
        ]
    )
    unique_virtual = np.asarray([float(row.get("unique_virtual_count", 0.0)) for row in successful_rows])
    cross_extent = np.asarray([float(row.get("cross_range_extent_20db_m", 0.0)) for row in successful_rows])

    aperture_norm = _normalize(aperture, larger_is_better=True)
    pslr_norm = _normalize(pslr, larger_is_better=True)
    islr_norm = _normalize(islr_rejection, larger_is_better=True)
    unique_norm = _normalize(unique_virtual, larger_is_better=True)
    compactness_norm = _normalize(cross_extent, larger_is_better=False)

    for index, row in enumerate(successful_rows):
        row["islr_rejection_db"] = float(islr_rejection[index])
        row["composite_score"] = float(
            0.30 * aperture_norm[index]
            + 0.25 * pslr_norm[index]
            + 0.20 * islr_norm[index]
            + 0.15 * unique_norm[index]
            + 0.10 * compactness_norm[index]
        )
    return successful_rows


def _row_snapshot(row: dict[str, object]) -> dict[str, object]:
    ordered_keys = [
        "case_name",
        "geometry_family",
        "summary_source",
        "tx_layout_name",
        "rx_layout_name",
        "tx_count",
        "rx_count",
        "tx_spacing_m",
        "rx_spacing_m",
        "virtual_aperture_span_m",
        "unique_virtual_count",
        "virtual_fill_factor",
        "pslr_db",
        "islr_db",
        "islr_rejection_db",
        "cross_range_extent_20db_m",
        "occupied_pixels_20db",
        "composite_score",
    ]
    return {key: row[key] for key in ordered_keys if key in row}


def _sorted_rows(rows: list[dict[str, object]], key: str, reverse: bool) -> list[dict[str, object]]:
    return sorted(rows, key=lambda row: float(row.get(key, 0.0)), reverse=reverse)


def _write_table_csv(output_path: Path, rows: list[dict[str, object]]) -> None:
    field_names: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in field_names:
                field_names.append(key)

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_names)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _save_overview_figure(output_path: Path, rows: list[dict[str, object]], title: str) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(16, 11), constrained_layout=True)

    families = sorted({str(row.get("geometry_family", "unknown")) for row in rows})
    markers = ["o", "^", "s", "D", "P", "X"]
    composite = np.asarray([float(row["composite_score"]) for row in rows], dtype=np.float64)
    channel_count = np.asarray([float(row.get("channel_count", 0.0)) for row in rows], dtype=np.float64)
    color_limits = (float(np.min(composite)), float(np.max(composite)))

    scatter_handle = None
    for family_index, family in enumerate(families):
        family_rows = [row for row in rows if str(row.get("geometry_family", "unknown")) == family]
        marker = markers[family_index % len(markers)]
        x_values = np.asarray([float(row.get("virtual_aperture_span_m", 0.0)) for row in family_rows])
        y_values = np.asarray([float(row.get("pslr_db", 0.0)) for row in family_rows])
        family_scores = np.asarray([float(row.get("composite_score", 0.0)) for row in family_rows])
        sizes = 60.0 + 12.0 * np.asarray([float(row.get("channel_count", 0.0)) for row in family_rows])
        scatter_handle = axes[0, 0].scatter(
            x_values,
            y_values,
            c=family_scores,
            cmap="viridis",
            vmin=color_limits[0],
            vmax=color_limits[1],
            s=sizes,
            marker=marker,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.3,
            label=family,
        )

    axes[0, 0].set_title("Aperture span vs PSLR")
    axes[0, 0].set_xlabel("Virtual aperture span [m]")
    axes[0, 0].set_ylabel("PSLR [dB]")
    axes[0, 0].grid(True, alpha=0.2)
    if len(families) > 1:
        axes[0, 0].legend(loc="best")

    axes[0, 1].scatter(
        [float(row.get("unique_virtual_count", 0.0)) for row in rows],
        [float(row.get("islr_rejection_db", 0.0)) for row in rows],
        c=composite,
        cmap="viridis",
        vmin=color_limits[0],
        vmax=color_limits[1],
        s=60.0 + 12.0 * channel_count,
        alpha=0.85,
        edgecolors="black",
        linewidths=0.3,
    )
    axes[0, 1].set_title("Unique virtual channels vs ISLR rejection")
    axes[0, 1].set_xlabel("Unique virtual count")
    axes[0, 1].set_ylabel("-ISLR [dB]")
    axes[0, 1].grid(True, alpha=0.2)

    axes[1, 0].scatter(
        [float(row.get("virtual_fill_factor", 0.0)) for row in rows],
        [float(row.get("cross_range_extent_20db_m", 0.0)) for row in rows],
        c=composite,
        cmap="viridis",
        vmin=color_limits[0],
        vmax=color_limits[1],
        s=60.0 + 12.0 * channel_count,
        alpha=0.85,
        edgecolors="black",
        linewidths=0.3,
    )
    axes[1, 0].set_title("Fill factor vs cross-range footprint")
    axes[1, 0].set_xlabel("Virtual fill factor")
    axes[1, 0].set_ylabel("Cross-range extent @ -20 dB [m]")
    axes[1, 0].grid(True, alpha=0.2)

    best_rows = _sorted_rows(rows, "composite_score", reverse=True)[:10]
    bar_labels = [str(row.get("case_name", "case")) for row in reversed(best_rows)]
    bar_values = [float(row.get("composite_score", 0.0)) for row in reversed(best_rows)]
    axes[1, 1].barh(bar_labels, bar_values, color="#255f85")
    axes[1, 1].set_title("Top composite score")
    axes[1, 1].set_xlabel("Composite score")
    axes[1, 1].grid(True, axis="x", alpha=0.2)

    if scatter_handle is not None:
        figure.colorbar(scatter_handle, ax=axes[:2, :2], shrink=0.88, label="Composite score")

    figure.suptitle(title)
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def analyze_summary_csv(
    summary_csv_paths: list[Path],
    output_dir: Path | None = None,
    top_k: int = 15,
    title: str | None = None,
) -> dict[str, object]:
    resolved_paths = [path.resolve() for path in summary_csv_paths]
    rows: list[dict[str, object]] = []
    for summary_csv_path in resolved_paths:
        rows.extend(_read_summary_rows(summary_csv_path))

    analysis_rows = _derive_analysis_rows(rows)
    if not analysis_rows:
        raise ValueError("No successful cases found in the provided summary.csv files.")

    if output_dir is None:
        if len(resolved_paths) == 1:
            output_dir = resolved_paths[0].parent
        else:
            output_dir = resolved_paths[0].parent / "combined_summary_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    ordered_rows = _sorted_rows(analysis_rows, "composite_score", reverse=True)
    ranking_table_path = output_dir / "ranking_table.csv"
    rankings_json_path = output_dir / "rankings.json"
    overview_png_path = output_dir / "ranking_overview.png"

    _write_table_csv(ranking_table_path, ordered_rows)

    rankings_payload = {
        "summary_csv_paths": [str(path) for path in resolved_paths],
        "case_count": len(rows),
        "successful_case_count": len(analysis_rows),
        "ranking_formula": {
            "composite_score": {
                "virtual_aperture_span_m": 0.30,
                "pslr_db": 0.25,
                "islr_rejection_db": 0.20,
                "unique_virtual_count": 0.15,
                "cross_range_extent_20db_m_inverse": 0.10,
            }
        },
        "rankings": {
            "top_composite_score": [_row_snapshot(row) for row in ordered_rows[:top_k]],
            "top_pslr_db": [_row_snapshot(row) for row in _sorted_rows(analysis_rows, "pslr_db", reverse=True)[:top_k]],
            "top_islr_rejection_db": [
                _row_snapshot(row) for row in _sorted_rows(analysis_rows, "islr_rejection_db", reverse=True)[:top_k]
            ],
            "top_virtual_aperture_span_m": [
                _row_snapshot(row) for row in _sorted_rows(analysis_rows, "virtual_aperture_span_m", reverse=True)[:top_k]
            ],
            "top_compact_cross_range": [
                _row_snapshot(row) for row in _sorted_rows(analysis_rows, "cross_range_extent_20db_m", reverse=False)[:top_k]
            ],
        },
        "rankings_by_family": {
            family: [
                _row_snapshot(row)
                for row in _sorted_rows(
                    [row for row in analysis_rows if str(row.get("geometry_family", "unknown")) == family],
                    "composite_score",
                    reverse=True,
                )[:top_k]
            ]
            for family in sorted({str(row.get("geometry_family", "unknown")) for row in analysis_rows})
        },
    }
    rankings_json_path.write_text(json.dumps(rankings_payload, indent=2), encoding="utf-8")

    figure_title = title or f"Sweep summary analysis ({len(analysis_rows)} successful cases)"
    _save_overview_figure(overview_png_path, ordered_rows, figure_title)

    return {
        "case_count": len(rows),
        "successful_case_count": len(analysis_rows),
        "ranking_table_path": str(ranking_table_path),
        "rankings_json_path": str(rankings_json_path),
        "overview_png_path": str(overview_png_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate one or more MIMO geometry sweep summary.csv files into rankings and overview plots.",
    )
    parser.add_argument("summary_csv", nargs="+", type=Path, help="One or more summary.csv files.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory for aggregated artifacts.")
    parser.add_argument("--top-k", type=int, default=15, help="How many top entries to store per ranking.")
    parser.add_argument("--title", type=str, default=None, help="Optional figure title override.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = analyze_summary_csv(args.summary_csv, output_dir=args.output_dir, top_k=args.top_k, title=args.title)
    print(f"case_count: {outputs['case_count']}")
    print(f"successful_case_count: {outputs['successful_case_count']}")
    print(f"saved_ranking_table: {outputs['ranking_table_path']}")
    print(f"saved_rankings_json: {outputs['rankings_json_path']}")
    print(f"saved_overview_png: {outputs['overview_png_path']}")


if __name__ == "__main__":
    main()