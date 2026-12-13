"""Label map -> smooth, web-ready surface meshes (GLB), plus virtual patch meshes.

Pipeline per structure:
  binary mask -> light Gaussian blur (anti-aliasing) -> marching cubes (scikit-image)
  -> scene-frame millimetres -> Taubin smoothing (volume preserving) -> GLB

We use scikit-image + trimesh rather than PyVista/VTK: they are pure-pip, light,
and trimesh writes glTF/GLB/STL/OBJ directly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage
from skimage import measure

from ..anatomy import BY_KEY, DERIVED, STRUCTURES
from .volume import Volume


def _hex_to_rgba(hex_color: str, alpha: int = 255) -> list[int]:
    h = hex_color.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [alpha]


def mask_to_mesh(mask: np.ndarray, vol: Volume, smoothing_iterations: int = 15,
                 blur_sigma: float = 0.8) -> trimesh.Trimesh | None:
    if mask.sum() < 8:
        return None
    padded = np.pad(mask.astype(np.float32), 2)  # closed surfaces at volume edges
    field = ndimage.gaussian_filter(padded, blur_sigma) if blur_sigma > 0 else padded
    if field.max() < 0.5:
        return None
    verts, faces, _, _ = measure.marching_cubes(field, level=0.5)
    verts = vol.voxel_to_scene(verts - 2.0)  # undo padding, to mm
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if smoothing_iterations > 0 and len(mesh.faces) > 0:
        trimesh.smoothing.filter_taubin(mesh, iterations=smoothing_iterations)
    mesh.fix_normals()
    return mesh


def build_structure_meshes(vol: Volume, out_dir: Path, smoothing_iterations: int = 15,
                           extra_masks: dict[str, np.ndarray] | None = None) -> list[dict]:
    """Write one GLB per structure. Returns a manifest for the frontend."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.glb"):
        old.unlink()
    manifest: list[dict] = []
    masks: dict[str, np.ndarray] = {}
    if vol.labels is not None:
        for s in STRUCTURES:
            m = vol.labels == s.label
            if m.any():
                masks[s.key] = m
    masks.update(extra_masks or {})

    for key, mask in masks.items():
        derived = key not in BY_KEY
        mesh = mask_to_mesh(mask, vol, smoothing_iterations, blur_sigma=0.6 if derived else 0.8)
        if mesh is None:
            continue
        color = DERIVED[key]["color"] if derived else BY_KEY[key].color
        mesh.visual.face_colors = _hex_to_rgba(color)
        path = out_dir / f"{key}.glb"
        mesh.export(path)
        manifest.append({
            "key": key,
            "file": path.name,
            "derived": derived,
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "surface_area_mm2": round(float(mesh.area), 1),
            "watertight": bool(mesh.is_watertight),
        })
    return manifest


# --- Virtual patches -------------------------------------------------------------

def patch_geometry(points_mm: list[list[float]]) -> dict:
    """Plane fit + area for a closed loop of points picked on the heart surface."""
    pts = np.asarray(points_mm, dtype=float)
    if len(pts) < 3:
        raise ValueError("A patch needs at least 3 boundary points.")
    centroid = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - centroid)
    normal, u, v = vt[2], vt[0], vt[1]
    uv = np.stack([(pts - centroid) @ u, (pts - centroid) @ v], axis=1)
    # Order points by angle so a sloppy click order still makes a simple polygon.
    order = np.argsort(np.arctan2(uv[:, 1], uv[:, 0]))
    uv, pts = uv[order], pts[order]
    x, y = uv[:, 0], uv[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    perimeter = float(np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1).sum())
    return {
        "centroid_mm": centroid.tolist(),
        "normal": normal.tolist(),
        "area_mm2": float(area),
        "equivalent_diameter_mm": float(np.sqrt(4 * area / np.pi)),
        "perimeter_mm": perimeter,
        "ordered_points_mm": pts.tolist(),
    }


def patch_mesh(points_mm: list[list[float]], thickness_mm: float = 0.6) -> trimesh.Trimesh:
    """Thin solid patch: fan-triangulated surface extruded along its normal."""
    g = patch_geometry(points_mm)
    rim = np.asarray(g["ordered_points_mm"])
    c = np.asarray(g["centroid_mm"])
    n = np.asarray(g["normal"]) * (thickness_mm / 2.0)
    k = len(rim)
    top = np.vstack([c + n, rim + n])
    bot = np.vstack([c - n, rim - n])
    verts = np.vstack([top, bot])
    faces = []
    for i in range(k):
        a, b = 1 + i, 1 + (i + 1) % k
        faces.append([0, a, b])                       # top fan
        faces.append([k + 1, k + 1 + b, k + 1 + a])   # bottom fan (reversed)
        faces.append([a, k + 1 + a, k + 1 + b])       # side wall
        faces.append([a, k + 1 + b, b])
    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=True)
    mesh.fix_normals()
    mesh.visual.face_colors = _hex_to_rgba(DERIVED["PATCH"]["color"])
    return mesh
