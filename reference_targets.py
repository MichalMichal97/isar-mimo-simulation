from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SyntheticScattererCloud:
    name: str
    description: str
    points: np.ndarray
    normals: np.ndarray
    area_weights: np.ndarray
    expected_range_separation_m: float | None = None


def _normalize(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def point_target(area_weight: float = 1.0) -> SyntheticScattererCloud:
    points = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    normals = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    area_weights = np.array([area_weight], dtype=np.float64)
    return SyntheticScattererCloud(
        name="point",
        description="Pojedynczy rozpraszacz w środku sceny.",
        points=points,
        normals=normals,
        area_weights=area_weights,
    )


def two_point_target(separation_m: float = 1.0, area_weight: float = 1.0) -> SyntheticScattererCloud:
    points = np.array(
        [
            [-0.5 * separation_m, 0.0, 0.0],
            [0.5 * separation_m, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    normals = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float64), (2, 1))
    area_weights = np.full(2, area_weight, dtype=np.float64)
    return SyntheticScattererCloud(
        name="two_points",
        description="Dwa rozpraszacze rozdzielone w osi range.",
        points=points,
        normals=normals,
        area_weights=area_weights,
        expected_range_separation_m=separation_m,
    )


def _sample_plate(
    tangent_u: np.ndarray,
    tangent_v: np.ndarray,
    normal: np.ndarray,
    length_u: float,
    length_v: float,
    spacing_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    u_coordinates = np.arange(0.0, length_u + 0.5 * spacing_m, spacing_m, dtype=np.float64)
    v_coordinates = np.arange(
        -0.5 * length_v,
        0.5 * length_v + 0.5 * spacing_m,
        spacing_m,
        dtype=np.float64,
    )
    uu, vv = np.meshgrid(u_coordinates, v_coordinates, indexing="xy")
    points = uu[..., None] * tangent_u[None, None, :] + vv[..., None] * tangent_v[None, None, :]
    points = points.reshape(-1, 3)
    normals = np.tile(normal[None, :], (points.shape[0], 1))
    area_weights = np.full(points.shape[0], spacing_m * spacing_m, dtype=np.float64)
    return points, normals, area_weights


def dihedral_target(size_m: float = 1.2, spacing_m: float = 0.12) -> SyntheticScattererCloud:
    edge_direction = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    tangent_a = _normalize(np.array([1.0, 1.0, 0.0], dtype=np.float64))
    tangent_b = _normalize(np.array([1.0, -1.0, 0.0], dtype=np.float64))
    normal_a = _normalize(np.array([1.0, -1.0, 0.0], dtype=np.float64))
    normal_b = _normalize(np.array([1.0, 1.0, 0.0], dtype=np.float64))

    points_a, normals_a, weights_a = _sample_plate(
        tangent_a,
        edge_direction,
        normal_a,
        length_u=size_m,
        length_v=size_m,
        spacing_m=spacing_m,
    )
    points_b, normals_b, weights_b = _sample_plate(
        tangent_b,
        edge_direction,
        normal_b,
        length_u=size_m,
        length_v=size_m,
        spacing_m=spacing_m,
    )

    points = np.vstack([points_a, points_b])
    normals = np.vstack([normals_a, normals_b])
    area_weights = np.concatenate([weights_a, weights_b])
    return SyntheticScattererCloud(
        name="dihedral",
        description="Dihedral 90 stopni otwarty w stronę radaru.",
        points=points,
        normals=normals,
        area_weights=area_weights,
    )


def simple_reference_target(area_weight: float = 0.08) -> SyntheticScattererCloud:
    fuselage_x = np.linspace(-1.6, 1.5, 17, dtype=np.float64)
    fuselage = np.column_stack(
        [
            fuselage_x,
            np.zeros_like(fuselage_x),
            np.zeros_like(fuselage_x),
        ]
    )
    wing_z = np.linspace(-2.5, 2.5, 21, dtype=np.float64)
    wings = np.column_stack(
        [
            np.full_like(wing_z, -0.15),
            np.zeros_like(wing_z),
            wing_z,
        ]
    )
    tail_z = np.linspace(-1.0, 1.0, 9, dtype=np.float64)
    tail = np.column_stack(
        [
            np.full_like(tail_z, -1.2),
            np.zeros_like(tail_z),
            tail_z,
        ]
    )
    nose = np.array([[1.9, 0.0, 0.0]], dtype=np.float64)
    points = np.vstack([fuselage, wings, tail, nose])
    normals = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float64), (points.shape[0], 1))
    area_weights = np.full(points.shape[0], area_weight, dtype=np.float64)
    return SyntheticScattererCloud(
        name="simple_reference",
        description="Prosty cel referencyjny o geometrii podobnej do planformy samolotu.",
        points=points,
        normals=normals,
        area_weights=area_weights,
    )


def build_reference_suite() -> list[SyntheticScattererCloud]:
    return [
        point_target(),
        two_point_target(),
        dihedral_target(),
        simple_reference_target(),
    ]