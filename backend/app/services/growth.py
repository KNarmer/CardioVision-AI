"""Pediatric somatic growth model.

Native cardiac structures grow with the child; synthetic patches and conduits do not.
This module projects native dimensions to a target age while holding prosthetic
material fixed, so a surgeon can see how a repair that fits today may become
relatively small later.

Model (deliberately simple and transparent):
  * Body surface area (BSA) from approximate population-median weight/height by age
    (Haycock formula).
  * Cardiac linear dimensions (vessel and valve diameters, chamber lengths) scale with
    sqrt(BSA), the allometric relationship commonly used for pediatric cardiac z-scores.
  * Cardiac output scales with BSA (constant cardiac index), so flow through a fixed
    conduit rises while its area does not.

The median table below is an APPROXIMATION of sex-averaged WHO/CDC growth medians for
teaching purposes. Replace ``GROWTH_MEDIANS`` with official tables (or the patient's own
growth chart) before relying on the numbers.
"""
from __future__ import annotations

import math

import numpy as np

# age (years): (weight kg, height cm) — approximate sex-averaged medians
GROWTH_MEDIANS: dict[float, tuple[float, float]] = {
    0.0: (3.4, 50.0),
    0.25: (6.0, 61.0),
    0.5: (7.6, 66.0),
    1.0: (9.6, 75.0),
    2.0: (12.2, 87.0),
    3.0: (14.3, 96.0),
    4.0: (16.3, 103.0),
    5.0: (18.4, 110.0),
    6.0: (20.7, 116.0),
    8.0: (25.6, 128.0),
    10.0: (32.0, 138.0),
    12.0: (40.5, 151.0),
    14.0: (51.0, 163.0),
    16.0: (59.0, 170.0),
    18.0: (64.0, 173.0),
}

CARDIAC_INDEX_L_MIN_M2 = 3.5  # typical resting cardiac index used throughout


def bsa_haycock(weight_kg: float, height_cm: float) -> float:
    return 0.024265 * weight_kg ** 0.5378 * height_cm ** 0.3964


def median_size(age_years: float) -> tuple[float, float]:
    """Interpolated (weight, height) for an age, clamped to the table range."""
    ages = np.array(sorted(GROWTH_MEDIANS))
    age = float(np.clip(age_years, ages[0], ages[-1]))
    w = np.interp(age, ages, [GROWTH_MEDIANS[a][0] for a in ages])
    h = np.interp(age, ages, [GROWTH_MEDIANS[a][1] for a in ages])
    return float(w), float(h)


def bsa_for_age(age_years: float) -> float:
    return bsa_haycock(*median_size(age_years))


def linear_scale(from_age: float, to_age: float) -> float:
    """Factor by which native cardiac linear dimensions change between two ages."""
    return math.sqrt(bsa_for_age(to_age) / bsa_for_age(from_age))


def cardiac_output_l_min(age_years: float) -> float:
    return CARDIAC_INDEX_L_MIN_M2 * bsa_for_age(age_years)


def project_growth(current_age: float, target_age: float, *,
                   native_diameters_mm: dict[str, float],
                   fixed_conduit_diameter_mm: float | None = None,
                   patch_area_mm2: float | None = None) -> dict:
    """Project native dimensions to ``target_age`` with prosthetics held fixed.

    Returns scale factors, projected diameters, and — if a fixed conduit is given — the
    simplified-Bernoulli gradient across it now and at the target age.
    """
    s = linear_scale(current_age, target_age)
    out: dict = {
        "current_age_years": current_age,
        "target_age_years": target_age,
        "bsa_now_m2": round(bsa_for_age(current_age), 3),
        "bsa_target_m2": round(bsa_for_age(target_age), 3),
        "native_linear_scale": round(s, 3),
        "native_area_scale": round(s * s, 3),
        "projected_native_diameters_mm": {k: round(v * s, 2) for k, v in native_diameters_mm.items()},
    }
    if patch_area_mm2:
        # A fixed patch covers a shrinking fraction of a growing native region.
        out["patch_area_mm2"] = round(patch_area_mm2, 1)
        out["patch_relative_area_at_target"] = round(1.0 / (s * s), 3)
    if fixed_conduit_diameter_mm:
        area_m2 = math.pi * (fixed_conduit_diameter_mm / 2000.0) ** 2
        grads = {}
        for label, age in (("now", current_age), ("target", target_age)):
            q = cardiac_output_l_min(age) / 60000.0  # m^3/s
            v_peak = (q / area_m2) * 2.5             # crude peak/mean systolic factor
            grads[label] = round(4.0 * v_peak ** 2, 1)  # simplified Bernoulli, mmHg
        out["fixed_conduit_diameter_mm"] = fixed_conduit_diameter_mm
        out["conduit_peak_gradient_mmhg"] = grads
    return out
