"""2D slice rendering for the "show your work" overlay.

The frontend places each slice as a textured plane inside the 3D model, so a surgeon
can check that the segmentation follows the real image. ``slice_corners`` gives the
plane's four corners in the scene frame so image and mesh line up exactly.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from ..anatomy import BY_LABEL
from .volume import Volume

AXES = {"sagittal": 0, "coronal": 1, "axial": 2}


def _window(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, [1, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    return np.clip((img - lo) / (hi - lo), 0, 1)


def slice_png(vol: Volume, axis: str, index: int, overlay: bool = True, alpha: float = 0.35) -> bytes:
    ax = AXES[axis]
    index = int(np.clip(index, 0, vol.shape[ax] - 1))
    img = np.take(vol.image, index, axis=ax)
    gray = _window(img)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    if overlay and vol.labels is not None:
        lab = np.take(vol.labels, index, axis=ax)
        for label, s in BY_LABEL.items():
            m = lab == label
            if m.any():
                c = np.array([int(s.color[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0
                rgb[m] = (1 - alpha) * rgb[m] + alpha * c
    # Array axes are (u, v); image rows should be v (flipped so up is up), cols u.
    out = (np.flipud(np.transpose(rgb, (1, 0, 2))) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, format="PNG")
    return buf.getvalue()


def slice_corners(vol: Volume, axis: str, index: int) -> dict:
    """Scene-frame corners for the textured plane: bottom-left, bottom-right, top-right, top-left.

    Texture u runs along the first in-plane axis, v along the second (matching slice_png).
    """
    ax = AXES[axis]
    in_plane = [a for a in range(3) if a != ax]
    n0, n1 = vol.shape[in_plane[0]] - 1, vol.shape[in_plane[1]] - 1
    corners = []
    for u, v in ((0, 0), (n0, 0), (n0, n1), (0, n1)):
        ijk = np.zeros(3)
        ijk[ax] = index
        ijk[in_plane[0]] = u
        ijk[in_plane[1]] = v
        corners.append(vol.voxel_to_scene(ijk[None])[0].round(3).tolist())
    return {"axis": axis, "index": int(index), "count": int(vol.shape[ax]), "corners_mm": corners}
