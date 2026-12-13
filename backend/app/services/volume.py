"""In-memory volume representation and the "scene" coordinate frame.

Every case is stored as an isotropic, RAS-oriented grid (``working_spacing_mm``).
The *scene frame* is millimetres in RAS orientation, centred on the volume centre:

    scene_xyz = (voxel_ijk - (shape - 1) / 2) * spacing

so x = patient Right, y = Anterior, z = Superior. Meshes, slice planes, danger
zones and patch points are all exchanged with the frontend in this frame. The
frontend rotates RAS (z-up) into Three.js (y-up) once, at the root of its scene.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Volume:
    image: np.ndarray                 # float32, shape (X, Y, Z), RAS orientation
    spacing: float                    # isotropic voxel size in mm
    labels: np.ndarray | None = None  # uint8, same shape, 0 = background
    meta: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(s) for s in self.image.shape)  # type: ignore[return-value]

    @property
    def center_index(self) -> np.ndarray:
        return (np.asarray(self.shape, dtype=float) - 1.0) / 2.0

    def voxel_to_scene(self, ijk: np.ndarray) -> np.ndarray:
        """(N,3) voxel indices -> (N,3) scene-frame millimetres."""
        return (np.asarray(ijk, dtype=float) - self.center_index) * self.spacing

    def scene_to_voxel(self, xyz: np.ndarray) -> np.ndarray:
        return np.asarray(xyz, dtype=float) / self.spacing + self.center_index

    @property
    def extent_mm(self) -> list[float]:
        return [float(s * self.spacing) for s in self.shape]

    def affine(self) -> np.ndarray:
        """NIfTI affine mapping voxel indices to the scene frame."""
        aff = np.diag([self.spacing, self.spacing, self.spacing, 1.0])
        aff[:3, 3] = -self.center_index * self.spacing
        return aff
