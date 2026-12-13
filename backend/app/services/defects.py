"""Derive a ventricular septal defect (VSD) from LV/RV labels.

Public CHD datasets label blood pools (LV, RV, ...) but not the defect itself. In a
heart with an intact septum the LV and RV blood pools are separated by septal
myocardium, so their labels never touch. Where they *do* touch, blood communicates
through a defect. We therefore define the VSD as the LV/RV contact surface.

Limitations: segmentation errors that bridge a thin septum can create a false
contact, and very small restrictive defects may fall below image resolution.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..anatomy import label_of
from .volume import Volume

FACE6 = ndimage.generate_binary_structure(3, 1)


def _contact_faces(a: np.ndarray, b: np.ndarray) -> tuple[int, np.ndarray, np.ndarray]:
    """Count voxel faces shared by masks a and b; return (#faces, a-side mask, b-side mask)."""
    faces = 0
    a_side = np.zeros_like(a)
    b_side = np.zeros_like(b)
    for axis in range(3):
        for shift in (1, -1):
            nb = np.roll(b, shift, axis=axis)
            # zero the wrapped slice
            idx = [slice(None)] * 3
            idx[axis] = slice(0, 1) if shift == 1 else slice(-1, None)
            nb[tuple(idx)] = False
            touch = a & nb
            faces += int(touch.sum())
            a_side |= touch
            b_side |= np.roll(touch, -shift, axis=axis)
    return faces, a_side, b_side


def derive_vsd(vol: Volume, min_faces: int = 3) -> dict:
    """Return VSD geometry in the scene frame, or ``{"present": False}``."""
    if vol.labels is None:
        return {"present": False, "reason": "no labels"}
    lv = vol.labels == label_of("LV")
    rv = vol.labels == label_of("RV")
    faces, lv_side, rv_side = _contact_faces(lv, rv)
    if faces < min_faces:
        return {"present": False, "contact_faces": faces}

    interface = lv_side | rv_side
    # Keep the largest connected contact patch (ignore stray single-voxel touches).
    lab, n = ndimage.label(interface, structure=np.ones((3, 3, 3)))
    if n > 1:
        sizes = ndimage.sum(interface, lab, index=range(1, n + 1))
        interface = lab == (int(np.argmax(sizes)) + 1)

    ijk = np.argwhere(interface)
    pts = vol.voxel_to_scene(ijk)
    center = pts.mean(axis=0)
    lv_c = vol.voxel_to_scene(np.argwhere(lv_side & interface)).mean(axis=0)
    rv_c = vol.voxel_to_scene(np.argwhere(rv_side & interface)).mean(axis=0)
    normal = rv_c - lv_c
    if np.linalg.norm(normal) < 1e-6:  # fall back to plane fit
        _, _, vt = np.linalg.svd(pts - center)
        normal = vt[-1]
    normal = normal / np.linalg.norm(normal)

    # Area: contact faces between the two sides of the kept patch.
    faces_kept, _, _ = _contact_faces(lv & interface, rv & interface)
    area = faces_kept * vol.spacing ** 2
    diameter = float(np.sqrt(4.0 * area / np.pi))

    # Rim: interface voxels on the outline of the contact patch, projected in-plane.
    eroded = ndimage.binary_erosion(interface, structure=FACE6)
    rim_pts = vol.voxel_to_scene(np.argwhere(interface & ~eroded))

    return {
        "present": True,
        "center_mm": center.round(2).tolist(),
        "normal_lv_to_rv": normal.round(4).tolist(),
        "area_mm2": round(float(area), 1),
        "equivalent_diameter_mm": round(diameter, 2),
        "contact_faces": int(faces_kept),
        "rim_points_mm": rim_pts.round(2).tolist(),
        "interface_points_mm": pts.round(2).tolist(),  # used for patch coverage
        "_mask": interface,  # internal, stripped before serialising
    }


def vsd_mask(vol: Volume) -> np.ndarray | None:
    info = derive_vsd(vol)
    if not info.get("present"):
        return None
    return ndimage.binary_dilation(info["_mask"], structure=FACE6, iterations=1)
