"""Synthetic congenital-heart "phantom" generator.

Produces an MRI-like image plus an HVSMR-2.0-compatible label map for a parametric
pediatric heart. Uses:
  * demo cases, so the whole app runs before any real data is downloaded;
  * unit tests;
  * synthetic pretraining data for the segmentation model (vary the parameters to
    generate thousands of anatomically plausible CHD variants).

Geometry is defined in millimetres in the scene frame (x=Right, y=Anterior,
z=Superior), for a ~1-year-old, then scaled by age with the growth model.
This is a simplified teaching geometry — not a patient anatomy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage

from ..anatomy import label_of
from .growth import linear_scale
from .volume import Volume

REFERENCE_AGE = 1.0


@dataclass
class PhantomParams:
    variant: str = "tof"              # "tof", "vsd", or "normal"
    age_years: float = 1.0
    vsd_diameter_mm: float = 8.0      # at the reference age; 0 = intact septum
    pa_stenosis_ratio: float = 1.0    # proximal PA radius / normal radius (ToF ~0.45)
    aortic_override_mm: float = 0.0   # shift of the aortic root toward the RV
    rv_wall_mm: float = 3.0           # RV myocardial thickness (image only)
    noise: float = 0.05
    seed: int = 0
    spacing_mm: float = 0.8

    @classmethod
    def preset(cls, variant: str, **overrides) -> "PhantomParams":
        presets = {
            "normal": dict(vsd_diameter_mm=0.0, pa_stenosis_ratio=1.0, aortic_override_mm=0.0, rv_wall_mm=2.5),
            "vsd": dict(vsd_diameter_mm=7.0, pa_stenosis_ratio=1.0, aortic_override_mm=0.0, rv_wall_mm=3.0),
            "tof": dict(vsd_diameter_mm=10.0, pa_stenosis_ratio=0.45, aortic_override_mm=4.0, rv_wall_mm=5.0),
        }
        if variant not in presets:
            raise ValueError(f"Unknown phantom variant '{variant}'. Use one of {sorted(presets)}.")
        return cls(variant=variant, **{**presets[variant], **overrides})


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def _ellipsoid(grid: np.ndarray, center, radii, axis) -> np.ndarray:
    """Oriented ellipsoid; ``axis`` is the direction of the third radius."""
    w = _unit(axis)
    tmp = np.array([1.0, 0.0, 0.0]) if abs(w[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = _unit(np.cross(w, tmp))
    v = np.cross(w, u)
    d = grid - np.asarray(center, dtype=float)
    q = (d @ u / radii[0]) ** 2 + (d @ v / radii[1]) ** 2 + (d @ w / radii[2]) ** 2
    return q <= 1.0


def _tube(grid: np.ndarray, nodes: list[tuple], spacing: float, origin: np.ndarray) -> np.ndarray:
    """Union of capsules along a polyline. ``nodes`` = [(x, y, z, radius), ...] in mm."""
    shape = grid.shape[:3]
    mask = np.zeros(shape, dtype=bool)
    pts = np.asarray(nodes, dtype=float)
    for a, b in zip(pts[:-1], pts[1:]):
        pa, ra, pb, rb = a[:3], a[3], b[:3], b[3]
        rmax = max(ra, rb)
        lo = np.floor((np.minimum(pa, pb) - rmax - origin) / spacing).astype(int)
        hi = np.ceil((np.maximum(pa, pb) + rmax - origin) / spacing).astype(int) + 1
        lo = np.clip(lo, 0, shape)
        hi = np.clip(hi, 0, shape)
        if np.any(hi <= lo):
            continue
        sub = grid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        ab = pb - pa
        t = np.clip(((sub - pa) @ ab) / max(ab @ ab, 1e-9), 0.0, 1.0)
        closest = pa + t[..., None] * ab
        dist = np.linalg.norm(sub - closest, axis=-1)
        radius = ra + t * (rb - ra)
        mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] |= dist <= radius
    return mask


def generate_phantom(params: PhantomParams | None = None) -> Volume:
    p = params or PhantomParams()
    rng = np.random.default_rng(p.seed)
    s = linear_scale(REFERENCE_AGE, p.age_years)  # anatomical scale factor
    spacing = p.spacing_mm

    # Field of view large enough for the vessels, scaled with age.
    half_extent = np.array([30.0, 30.0, 44.0]) * s
    shape = tuple(int(np.ceil(2 * h / spacing)) for h in half_extent)
    origin = -(np.asarray(shape) - 1) / 2.0 * spacing
    axes = [origin[i] + spacing * np.arange(shape[i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)

    def S(*xyz):  # scale a point
        return tuple(np.asarray(xyz, dtype=float) * s)

    # --- Chambers -------------------------------------------------------------
    lv_c, rv_c = np.array(S(-8, -4, -6)), np.array(S(6, 8, -4))
    lv_m = _ellipsoid(grid, lv_c, np.array([11, 10, 16]) * s, axis=(-0.5, 0.5, -0.7))
    rv_m = _ellipsoid(grid, rv_c, np.array([12, 9, 14]) * s, axis=(0.2, 0.6, -0.75))
    la_m = _ellipsoid(grid, S(-6, -16, 10), np.array([9, 7, 8]) * s, axis=(0, 0, 1))
    ra_m = _ellipsoid(grid, S(14, -4, 8), np.array([9, 9, 10]) * s, axis=(0, 0, 1))

    # Septum: a slab between LV and RV; LV/RV each keep only their side of it.
    n = _unit(rv_c - lv_c)
    mid = (lv_c + rv_c) / 2.0
    signed = (grid - mid) @ n
    half_septum = 2.5 * s
    lv = lv_m & (signed < -half_septum)
    rv = rv_m & (signed > half_septum)

    # VSD: a cylinder through the septum just below the aortic root (perimembranous).
    aortic_root = np.array(S(-3 + p.aortic_override_mm, 0, 2))
    # Below the aortic root; with an overriding aorta (ToF) the root moves over the defect.
    vsd_center = aortic_root - ((aortic_root - mid) @ n) * n + np.array([0, 0, -(8.0 - p.aortic_override_mm) * s])
    if p.vsd_diameter_mm > 0:
        r_vsd = p.vsd_diameter_mm * s / 2.0
        rel = grid - vsd_center
        along = rel @ n
        radial = np.linalg.norm(rel - along[..., None] * n, axis=-1)
        hole = (radial <= r_vsd) & (np.abs(along) <= half_septum + 2 * spacing)
        lv |= hole & (along < 0)
        rv |= hole & (along >= 0)

    labels = np.zeros(shape, dtype=np.uint8)
    labels[ra_m] = label_of("RA")
    labels[la_m] = label_of("LA")
    labels[rv] = label_of("RV")
    labels[lv] = label_of("LV")

    # --- Great vessels ----------------------------------------------------------
    ov = p.aortic_override_mm
    ao_nodes = [(*S(-3 + ov, 0, 2), 5.5 * s), (*S(-2 + ov * 0.5, 0.5, 14), 5.5 * s),
                (*S(-3, -1, 26), 5.2 * s), (*S(-10, -10, 29), 5.0 * s),
                (*S(-14, -17, 20), 4.8 * s), (*S(-14, -17, -40), 4.5 * s)]
    pa_r = 5.0 * s
    pa_throat = pa_r * p.pa_stenosis_ratio
    pa_nodes = [(*S(6, 12, 2), pa_r), (*S(5, 13, 7), pa_throat), (*S(3, 13, 12), pa_throat),
                (*S(1, 12.5, 17), pa_r * 0.9), (*S(0, 12, 22), pa_r * 0.9)]
    lpa_nodes = [(*S(0, 12, 22), 3.5 * s * max(p.pa_stenosis_ratio, 0.7)), (*S(-14, 4, 22), 3.2 * s)]
    rpa_nodes = [(*S(0, 12, 22), 3.5 * s * max(p.pa_stenosis_ratio, 0.7)), (*S(15, 6, 20), 3.2 * s)]
    svc_nodes = [(*S(14, -5, 14), 4.0 * s), (*S(14, -6, 44), 4.0 * s)]
    ivc_nodes = [(*S(13, -5, 2), 4.5 * s), (*S(12, -6, -44), 4.5 * s)]

    vessels = [("IVC", ivc_nodes), ("SVC", svc_nodes),
               ("PA", pa_nodes), ("PA", lpa_nodes), ("PA", rpa_nodes), ("AO", ao_nodes)]
    for key, nodes in vessels:
        m = _tube(grid, nodes, spacing, origin)
        # Vessels may enter their own chamber but must not erase the LV/RV septal
        # relationship: never overwrite the opposite ventricle.
        if key == "AO":
            m &= labels != label_of("RV")
        if key == "PA":
            m &= labels != label_of("LV")
        labels[m] = label_of(key)

    # --- Image synthesis (bright-blood MRI look) -------------------------------------
    blood = labels > 0
    myo_band = ndimage.binary_dilation(lv, iterations=max(1, round(3.0 * s / spacing))) & ~blood
    rv_band = ndimage.binary_dilation(rv, iterations=max(1, round(p.rv_wall_mm * s / spacing))) & ~blood
    image = np.full(shape, 0.15, dtype=np.float32)
    image += ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), 6) * 0.25
    image[myo_band | rv_band] = 0.42
    image[blood] = 1.0
    image = ndimage.gaussian_filter(image, 0.8)
    image += rng.normal(0.0, p.noise, shape).astype(np.float32)
    image = np.clip(image, 0.0, 1.3).astype(np.float32)

    meta = {"source": "phantom", "phantom": asdict(p), "age_years": p.age_years}
    return Volume(image=image, spacing=spacing, labels=labels, meta=meta)


def random_phantom_params(rng: np.random.Generator, spacing_mm: float = 0.8) -> PhantomParams:
    """Sample a plausible CHD variant — used for synthetic pretraining."""
    variant = rng.choice(["normal", "vsd", "tof"], p=[0.2, 0.4, 0.4])
    base = PhantomParams.preset(str(variant))
    base.age_years = float(rng.uniform(0.1, 6.0))
    if variant != "normal":
        base.vsd_diameter_mm = float(rng.uniform(3.0, 12.0))
    if variant == "tof":
        base.pa_stenosis_ratio = float(rng.uniform(0.3, 0.7))
        base.aortic_override_mm = float(rng.uniform(2.0, 6.0))
    base.noise = float(rng.uniform(0.02, 0.12))
    base.seed = int(rng.integers(0, 2**31 - 1))
    base.spacing_mm = spacing_mm
    return base
