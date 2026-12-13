"""Vessel centerlines and radius profiles from a label map.

For each great vessel we:
  1. compute a 3D skeleton of its mask,
  2. find the main path from the vessel's root (near its ventricle) to the farthest
     skeleton point (graph shortest paths over the 26-connected skeleton),
  3. read the inscribed radius at each path point from a Euclidean distance transform.

The radius profile gives the narrowest point (e.g. infundibular / valvar pulmonary
stenosis in Tetralogy of Fallot), a reference radius, and a path for flow particles.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from ..anatomy import BY_KEY, label_of
from .volume import Volume

# Which chamber each vessel arises from (used to find the root end).
VESSEL_ROOTS = {"AO": "LV", "PA": "RV", "SVC": "RA", "IVC": "RA"}
# Fraction of the root-first path treated as the "trunk" when looking for stenosis,
# so that naturally smaller branches (LPA/RPA, descending aorta) are not mistaken for it.
TRUNK_FRACTION = {"PA": 0.55, "AO": 0.4}


def _skeleton_graph(skel_ijk: np.ndarray):
    index = {tuple(p): i for i, p in enumerate(skel_ijk)}
    rows, cols, w = [], [], []
    offsets = [np.array([dx, dy, dz]) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
               if (dx, dy, dz) != (0, 0, 0)]
    for i, p in enumerate(skel_ijk):
        for off in offsets:
            j = index.get(tuple(p + off))
            if j is not None:
                rows.append(i)
                cols.append(j)
                w.append(float(np.linalg.norm(off)))
    n = len(skel_ijk)
    return coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr()


def vessel_profile(vol: Volume, key: str, max_points: int = 120) -> dict | None:
    """Centerline + radius profile for one vessel, root-first, in the scene frame."""
    if vol.labels is None:
        return None
    mask = vol.labels == label_of(key)
    if mask.sum() < 50:
        return None
    # Largest component only.
    lab, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, lab, index=range(1, n + 1))
        mask = lab == (int(np.argmax(sizes)) + 1)

    edt = ndimage.distance_transform_edt(mask) * vol.spacing  # mm to nearest wall
    skel = skeletonize(mask)
    ijk = np.argwhere(skel)
    if len(ijk) < 3:
        return None

    graph = _skeleton_graph(ijk)
    root_key = VESSEL_ROOTS.get(key)
    root_mask = vol.labels == label_of(root_key) if root_key else None
    if root_mask is not None and root_mask.any():
        root_c = np.argwhere(root_mask).mean(axis=0)
        start = int(np.argmin(np.linalg.norm(ijk - root_c, axis=1)))
    else:
        start = 0
    dist, pred = dijkstra(graph, indices=start, return_predecessors=True)
    finite = np.isfinite(dist)
    end = int(np.argmax(np.where(finite, dist, -1)))

    path = [end]
    while path[-1] != start and pred[path[-1]] >= 0:
        path.append(int(pred[path[-1]]))
    path = path[::-1]
    if len(path) < 3:
        return None
    if len(path) > max_points:
        path = [path[i] for i in np.linspace(0, len(path) - 1, max_points).round().astype(int)]

    p_ijk = ijk[path]
    radii = edt[tuple(p_ijk.T)] + vol.spacing * 0.5  # centre of voxel to wall
    pts = vol.voxel_to_scene(p_ijk)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arclen = np.concatenate([[0.0], np.cumsum(seg)])

    # Ignore the first few points where the skeleton meets the chamber, and search the
    # trunk only (see TRUNK_FRACTION).
    k = max(2, len(radii) // 12)
    trunk_end = int(np.searchsorted(arclen, TRUNK_FRACTION.get(key, 1.0) * arclen[-1]))
    trunk_end = int(np.clip(trunk_end, k + 2, len(radii)))
    trunk = radii[k:trunk_end]
    r_ref = float(np.percentile(trunk, 75))
    i_min = int(np.argmin(trunk)) + k
    return {
        "key": key,
        "name": BY_KEY[key].name,
        "points_mm": pts.round(2).tolist(),
        "radius_mm": radii.round(2).tolist(),
        "arclength_mm": arclen.round(2).tolist(),
        "length_mm": round(float(arclen[-1]), 1),
        "reference_radius_mm": round(r_ref, 2),
        "min_radius_mm": round(float(radii[i_min]), 2),
        "min_radius_index": i_min,
        "min_radius_location_mm": pts[i_min].round(2).tolist(),
        "root_radius_mm": round(float(np.median(radii[k:2 * k + 1])) if len(radii) > 3 * k else float(radii[0]), 2),
        "stenosis_ratio": round(float(radii[i_min]) / r_ref, 3) if r_ref > 0 else None,
    }


def structure_volumes_ml(vol: Volume) -> dict[str, float]:
    if vol.labels is None:
        return {}
    counts = np.bincount(vol.labels.ravel(), minlength=10)
    voxel_ml = vol.spacing ** 3 / 1000.0
    return {s.key: round(float(counts[s.label] * voxel_ml), 2) for s in BY_KEY.values() if counts[s.label] > 0}


def measure_case(vol: Volume) -> dict:
    return {
        "volumes_ml": structure_volumes_ml(vol),
        "vessels": {k: vessel_profile(vol, k) for k in ("AO", "PA")},
    }
