"""Conduction-system caution zone (heuristic) and patch proximity checks.

In a perimembranous VSD the atrioventricular conduction axis (bundle of His) runs
along the postero-inferior rim of the defect, which is why surgeons place sutures
away from that rim. We highlight the rim sector facing posterior-inferior as a
caution zone and warn when a virtual patch boundary comes close to it.

This is an ANATOMICAL HEURISTIC for rehearsal and teaching. It does not locate the
conduction tissue in a specific patient, and the true course varies with defect type
(e.g. muscular or doubly committed defects, AV septal defects, discordant connections).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .volume import Volume

POSTERO_INFERIOR = np.array([0.0, -1.0, -1.0]) / np.sqrt(2.0)  # scene frame (RAS)


def conduction_zone(vsd: dict, vol: Volume, sector_deg: float = 110.0) -> dict:
    if not vsd.get("present"):
        return {"present": False}
    rim = np.asarray(vsd["rim_points_mm"], dtype=float)
    center = np.asarray(vsd["center_mm"])
    normal = np.asarray(vsd["normal_lv_to_rv"])
    # Postero-inferior direction projected into the plane of the defect.
    d = POSTERO_INFERIOR - (POSTERO_INFERIOR @ normal) * normal
    if np.linalg.norm(d) < 1e-6:
        d = np.array([0.0, 0.0, -1.0])
    d /= np.linalg.norm(d)
    rel = rim - center
    rel_in = rel - (rel @ normal)[:, None] * normal
    norms = np.linalg.norm(rel_in, axis=1) + 1e-9
    cosang = (rel_in @ d) / norms
    zone = rim[cosang >= np.cos(np.radians(sector_deg / 2.0))]
    if len(zone) == 0:
        return {"present": False}

    # Voxel mask (dilated ~2 mm) so it can be meshed like any other structure.
    mask = np.zeros(vol.shape, dtype=bool)
    ijk = np.round(vol.scene_to_voxel(zone)).astype(int)
    ijk = ijk[np.all((ijk >= 0) & (ijk < np.asarray(vol.shape)), axis=1)]
    mask[tuple(ijk.T)] = True
    mask = ndimage.binary_dilation(mask, iterations=max(1, round(2.0 / vol.spacing)))
    return {
        "present": True,
        "points_mm": zone.round(2).tolist(),
        "direction": d.round(4).tolist(),
        "note": "Heuristic postero-inferior VSD rim sector; not a patient-specific conduction map.",
        "_mask": mask,
    }


def check_patch_proximity(patch_points_mm: list[list[float]], zone: dict,
                          warn_mm: float = 3.0) -> dict:
    """Distance from the patch boundary (suture line) to the caution zone."""
    if not zone.get("present"):
        return {"checked": False, "reason": "No caution zone for this case."}
    p = np.asarray(patch_points_mm, dtype=float)
    z = np.asarray(zone["points_mm"], dtype=float)
    # Sample the boundary densely so long edges are checked too.
    loop = np.vstack([p, p[:1]])
    samples = np.concatenate([np.linspace(a, b, 8, endpoint=False) for a, b in zip(loop[:-1], loop[1:])])
    dists = np.linalg.norm(samples[:, None, :] - z[None, :, :], axis=-1)
    min_d = float(dists.min())
    i, _ = np.unravel_index(np.argmin(dists), dists.shape)
    return {
        "checked": True,
        "min_distance_mm": round(min_d, 2),
        "closest_boundary_point_mm": samples[i].round(2).tolist(),
        "warning": min_d < warn_mm,
        "threshold_mm": warn_mm,
        "message": (f"Patch boundary passes {min_d:.1f} mm from the conduction caution zone."
                    if min_d < warn_mm else "Patch boundary is clear of the caution zone."),
    }
