"""How virtual patches change the geometry fed to the physics model.

Two repair types are recognised automatically from where the patch is drawn:
  * VSD closure  - the patch lies over the derived VSD; it removes the covered part
    of the defect (residual area = uncovered fraction).
  * RVOT / transannular patch - the patch lies over the narrowest point of the
    pulmonary outflow; inserting a strip of width w into the circumference enlarges
    the throat radius by about w / (2*pi).

A patch that is near neither is reported as "unassigned" and has no hemodynamic effect.
"""
from __future__ import annotations

import numpy as np

from ..mesh_generator import patch_geometry

VSD_ATTACH_MM = 8.0
RVOT_ATTACH_MM = 10.0


def _point_in_polygon(pt2: np.ndarray, poly2: np.ndarray) -> np.ndarray:
    """Vectorised even-odd test. pt2 (N,2), poly2 (M,2)."""
    x, y = pt2[:, 0], pt2[:, 1]
    inside = np.zeros(len(pt2), dtype=bool)
    xj, yj = poly2[-1]
    for xi, yi in poly2:
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        inside ^= cond
        xj, yj = xi, yi
    return inside


def vsd_coverage(patch: dict, vsd_points_mm: np.ndarray, max_plane_dist_mm: float = 6.0) -> float:
    """Fraction of VSD interface points that the patch polygon covers."""
    if len(vsd_points_mm) == 0:
        return 0.0
    c = np.asarray(patch["centroid_mm"])
    n = np.asarray(patch["normal"])
    rim = np.asarray(patch["ordered_points_mm"])
    # In-plane basis
    tmp = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, tmp)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    rel = vsd_points_mm - c
    near = np.abs(rel @ n) <= max_plane_dist_mm
    poly2 = np.stack([(rim - c) @ u, (rim - c) @ v], axis=1)
    pts2 = np.stack([rel @ u, rel @ v], axis=1)
    covered = _point_in_polygon(pts2, poly2) & near
    return float(covered.mean())


def classify_and_apply(patches: list[list[list[float]]], vsd: dict, vsd_points_mm: np.ndarray,
                       pa_profile: dict | None) -> tuple[dict, list[dict]]:
    """Return (geometry adjustments, per-patch reports)."""
    vsd_area = float(vsd.get("area_mm2", 0.0)) if vsd.get("present") else 0.0
    covered_fraction = 0.0
    r_min = pa_profile["min_radius_mm"] if pa_profile else None
    r_ref = pa_profile["reference_radius_mm"] if pa_profile else None
    throat = np.asarray(pa_profile["min_radius_location_mm"]) if pa_profile else None
    r_new = r_min
    reports = []

    for i, pts in enumerate(patches):
        g = patch_geometry(pts)
        c = np.asarray(g["centroid_mm"])
        report = {"index": i, "area_mm2": round(g["area_mm2"], 1),
                  "equivalent_diameter_mm": round(g["equivalent_diameter_mm"], 2), "type": "unassigned"}

        d_vsd = (np.linalg.norm(c - np.asarray(vsd["center_mm"]))
                 - vsd.get("equivalent_diameter_mm", 0) / 2) if vsd.get("present") else np.inf
        d_rvot = (np.linalg.norm(c - throat) - r_min) if throat is not None else np.inf

        if d_vsd <= VSD_ATTACH_MM and d_vsd <= d_rvot:
            cov = vsd_coverage(g, vsd_points_mm)
            covered_fraction = max(covered_fraction, cov)
            report.update(type="vsd_closure", coverage=round(cov, 3),
                          distance_to_defect_mm=round(float(max(d_vsd, 0)), 1))
        elif d_rvot <= RVOT_ATTACH_MM and r_min is not None:
            # Strip width: the patch's shorter in-plane extent.
            rim = np.asarray(g["ordered_points_mm"])
            _, sv, _ = np.linalg.svd(rim - c)
            width = float(2.0 * sv[1] / np.sqrt(len(rim) / 2.0)) if len(rim) > 2 else g["equivalent_diameter_mm"]
            width = float(np.clip(width, 0.5 * g["equivalent_diameter_mm"], 1.5 * g["equivalent_diameter_mm"]))
            enlarged = r_min + width / (2.0 * np.pi)
            r_new = max(r_new, min(enlarged, 1.15 * r_ref))
            report.update(type="rvot_patch", strip_width_mm=round(width, 2),
                          new_throat_radius_mm=round(r_new, 2),
                          distance_to_throat_mm=round(float(max(d_rvot, 0)), 1))
        reports.append(report)

    adjust = {
        "vsd_area_mm2": vsd_area * (1.0 - covered_fraction),
        "vsd_covered_fraction": covered_fraction,
        "rvot_min_radius_mm": r_new,
    }
    return adjust, reports
