from __future__ import annotations

import argparse
import json
import math
import struct
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class MeshSummary:
    mesh_triangle_count: int
    scatterer_count: int
    total_area_m2: float
    bbox_min: list[float]
    bbox_max: list[float]
    bbox_span: list[float]
    source: str


@dataclass
class ScattererCloud:
    points: np.ndarray
    normals: np.ndarray
    area_weights: np.ndarray
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    total_area_m2: float


def detect_binary_stl(path: Path) -> bool:
    with path.open("rb") as handle:
        header = handle.read(80)
        count_bytes = handle.read(4)
        if len(header) != 80 or len(count_bytes) != 4:
            return False
        triangle_count = struct.unpack("<I", count_bytes)[0]
    expected_size = 84 + triangle_count * 50
    return expected_size == path.stat().st_size


def load_binary_stl(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        handle.seek(80)
        triangle_count = struct.unpack("<I", handle.read(4))[0]
        raw = handle.read(triangle_count * 50)

    dtype = np.dtype(
        [
            ("normal", "<f4", 3),
            ("v1", "<f4", 3),
            ("v2", "<f4", 3),
            ("v3", "<f4", 3),
            ("attr", "<u2"),
        ]
    )
    packed = np.frombuffer(raw, dtype=dtype)
    triangles = np.stack([packed["v1"], packed["v2"], packed["v3"]], axis=1)
    return triangles.astype(np.float64, copy=False)


def load_ascii_stl(path: Path) -> np.ndarray:
    triangles: list[np.ndarray] = []
    current_vertices: list[list[float]] = []

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line.startswith("vertex"):
                continue
            _, x_str, y_str, z_str = line.split()
            current_vertices.append([float(x_str), float(y_str), float(z_str)])
            if len(current_vertices) == 3:
                triangles.append(np.array(current_vertices, dtype=np.float64))
                current_vertices = []

    if not triangles:
        raise ValueError(f"Could not parse STL triangles from {path}")

    return np.stack(triangles, axis=0)


def load_stl(path: Path) -> np.ndarray:
    if detect_binary_stl(path):
        return load_binary_stl(path)
    return load_ascii_stl(path)


def triangle_metrics(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    edge_1 = triangles[:, 1] - triangles[:, 0]
    edge_2 = triangles[:, 2] - triangles[:, 0]
    cross = np.cross(edge_1, edge_2)
    double_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * double_area

    normals = np.zeros_like(cross)
    non_zero = double_area > 0.0
    normals[non_zero] = cross[non_zero] / double_area[non_zero, None]
    centroids = triangles.mean(axis=1)
    return areas, normals, centroids


def sample_triangle(
    triangle: np.ndarray,
    sample_count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if sample_count == 1:
        return triangle.mean(axis=0, keepdims=True)

    u = rng.random(sample_count)
    v = rng.random(sample_count)
    reflect = (u + v) > 1.0
    u[reflect] = 1.0 - u[reflect]
    v[reflect] = 1.0 - v[reflect]
    w = 1.0 - u - v
    barycentric = np.column_stack([u, v, w])
    return barycentric @ triangle


def build_scatterer_cloud(
    triangles: np.ndarray,
    spacing_m: float,
    seed: int,
    center_model: bool,
) -> ScattererCloud:
    if spacing_m <= 0.0:
        raise ValueError("spacing_m must be positive")

    areas, normals, _ = triangle_metrics(triangles)
    valid = areas > 0.0
    triangles = triangles[valid]
    areas = areas[valid]
    normals = normals[valid]

    bbox_min = triangles.reshape(-1, 3).min(axis=0)
    bbox_max = triangles.reshape(-1, 3).max(axis=0)
    bbox_center = 0.5 * (bbox_min + bbox_max)

    if center_model:
        triangles = triangles - bbox_center[None, None, :]
        bbox_min = bbox_min - bbox_center
        bbox_max = bbox_max - bbox_center

    cell_area = spacing_m**2
    sample_counts = np.maximum(1, np.ceil(areas / cell_area).astype(int))
    total_samples = int(sample_counts.sum())

    points = np.empty((total_samples, 3), dtype=np.float64)
    scatter_normals = np.empty((total_samples, 3), dtype=np.float64)
    area_weights = np.empty(total_samples, dtype=np.float64)

    rng = np.random.default_rng(seed)
    write_index = 0
    for triangle, normal, area, sample_count in zip(triangles, normals, areas, sample_counts):
        sampled = sample_triangle(triangle, int(sample_count), rng)
        next_index = write_index + sampled.shape[0]
        points[write_index:next_index] = sampled
        scatter_normals[write_index:next_index] = normal
        area_weights[write_index:next_index] = area / sampled.shape[0]
        write_index = next_index

    return ScattererCloud(
        points=points,
        normals=scatter_normals,
        area_weights=area_weights,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        total_area_m2=float(areas.sum()),
    )


def save_preview(path: Path, cloud: ScattererCloud) -> None:
    weights = cloud.area_weights / cloud.area_weights.max()
    figure, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    projections = [
        (0, 1, "x [m]", "y [m]", "XY"),
        (0, 2, "x [m]", "z [m]", "XZ"),
        (2, 1, "z [m]", "y [m]", "ZY"),
    ]

    for axis, (idx_x, idx_y, label_x, label_y, title) in zip(axes, projections):
        axis.scatter(
            cloud.points[:, idx_x],
            cloud.points[:, idx_y],
            s=3.0,
            c=weights,
            cmap="viridis",
            alpha=0.7,
            linewidths=0.0,
        )
        axis.set_title(title)
        axis.set_xlabel(label_x)
        axis.set_ylabel(label_y)
        axis.set_aspect("equal")
        axis.grid(True, alpha=0.2)

    figure.suptitle("Scatterer cloud sampled from STL")
    figure.savefig(path, dpi=180)
    plt.close(figure)


def save_cloud(path: Path, cloud: ScattererCloud, source: Path, mesh_triangle_count: int) -> None:
    np.savez_compressed(
        path,
        points=cloud.points,
        normals=cloud.normals,
        area_weights=cloud.area_weights,
        bbox_min=cloud.bbox_min,
        bbox_max=cloud.bbox_max,
        total_area_m2=cloud.total_area_m2,
        mesh_triangle_count=mesh_triangle_count,
        source=str(source),
    )


def save_summary(path: Path, cloud: ScattererCloud, source: Path, mesh_triangle_count: int) -> None:
    summary = MeshSummary(
        mesh_triangle_count=mesh_triangle_count,
        scatterer_count=int(cloud.points.shape[0]),
        total_area_m2=cloud.total_area_m2,
        bbox_min=cloud.bbox_min.tolist(),
        bbox_max=cloud.bbox_max.tolist(),
        bbox_span=(cloud.bbox_max - cloud.bbox_min).tolist(),
        source=str(source),
    )
    path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")


def default_output_prefix(input_path: Path) -> Path:
    script_dir = Path(__file__).resolve().parent
    output_dir = script_dir.parent / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = input_path.stem.replace(" ", "_").replace(".", "_").lower()
    return output_dir / f"{stem}_scatterers"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert STL mesh into a scatterer cloud.")
    parser.add_argument("input_stl", type=Path, help="Path to the STL file.")
    parser.add_argument("--spacing-m", type=float, default=0.25, help="Nominal scatterer spacing.")
    parser.add_argument("--seed", type=int, default=7, help="Random seed for barycentric sampling.")
    parser.add_argument(
        "--no-center",
        action="store_true",
        help="Keep the original model offset instead of centering the bounding box at the origin.",
    )
    parser.add_argument("--output-prefix", type=Path, default=None, help="Prefix for .npz/.png/.json outputs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input_stl.resolve()
    triangles = load_stl(input_path)
    mesh_triangle_count = int(triangles.shape[0])
    cloud = build_scatterer_cloud(
        triangles=triangles,
        spacing_m=args.spacing_m,
        seed=args.seed,
        center_model=not args.no_center,
    )

    output_prefix = args.output_prefix or default_output_prefix(input_path)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    save_cloud(output_prefix.with_suffix(".npz"), cloud, input_path, mesh_triangle_count)
    save_preview(output_prefix.with_suffix(".png"), cloud)
    save_summary(output_prefix.with_suffix(".json"), cloud, input_path, mesh_triangle_count)

    bbox_span = cloud.bbox_max - cloud.bbox_min
    print(f"input: {input_path}")
    print(f"scatterers: {cloud.points.shape[0]}")
    print(f"total_area_m2: {cloud.total_area_m2:.3f}")
    print(f"bbox_span_m: {bbox_span[0]:.3f}, {bbox_span[1]:.3f}, {bbox_span[2]:.3f}")
    print(f"saved_npz: {output_prefix.with_suffix('.npz')}")
    print(f"saved_png: {output_prefix.with_suffix('.png')}")
    print(f"saved_json: {output_prefix.with_suffix('.json')}")


if __name__ == "__main__":
    main()
