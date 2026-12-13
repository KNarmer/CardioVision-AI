"""Glue between a stored case, user patches, and the physics engines."""
from __future__ import annotations

import math
from dataclasses import fields
from functools import lru_cache

import numpy as np

from ...config import get_settings
from .patches import classify_and_apply
from .physics import Geometry, LumpedStenosisModel, Physiology, solve


@lru_cache(maxsize=1)
def stenosis_model():
    """PINN if trained weights exist and torch is installed, else the lumped model."""
    path = get_settings().models_dir / get_settings().pinn_checkpoint
    if path.exists():
        try:
            from .pinn import PINNStenosisModel, load_pinn
            model = load_pinn(path)
            if model is not None:
                return PINNStenosisModel(model)
        except ImportError:
            pass
    return LumpedStenosisModel()


def physiology_from(age_years: float, overrides: dict | None) -> Physiology:
    allowed = {f.name for f in fields(Physiology)}
    values = {"age_years": age_years}
    values.update({k: v for k, v in (overrides or {}).items() if k in allowed and v is not None})
    return Physiology(**values)


def _flow_paths(analysis: dict, qp: float, qs: float) -> list[dict]:
    """Centerlines with mean velocity per point, for animated flow particles."""
    out = []
    for key, q in (("PA", qp), ("AO", qs)):
        prof = analysis.get("measurements", {}).get("vessels", {}).get(key)
        if not prof:
            continue
        r = np.asarray(prof["radius_mm"]) / 1000.0
        v = (q / 60000.0) / (math.pi * np.maximum(r, 1e-4) ** 2)
        out.append({"key": key, "points_mm": prof["points_mm"], "velocity_m_s": np.round(v, 3).tolist()})
    return out


def simulate(analysis: dict, age_years: float, patches: list[list[list[float]]] | None = None,
             physiology: dict | None = None) -> dict:
    vsd = analysis.get("vsd", {"present": False})
    pa = analysis.get("measurements", {}).get("vessels", {}).get("PA")
    if pa is None:
        return {"available": False, "reason": "Pulmonary artery not segmented; cannot estimate RVOT flow."}

    ph = physiology_from(age_years, physiology)
    model = stenosis_model()
    base_geom = Geometry(
        vsd_area_mm2=float(vsd.get("area_mm2", 0.0)) if vsd.get("present") else 0.0,
        rvot_min_radius_mm=float(pa["min_radius_mm"]),
        rvot_ref_radius_mm=float(pa["reference_radius_mm"]),
    )
    baseline = solve(base_geom, ph, model)

    patches = patches or []
    interface = np.asarray(vsd.get("interface_points_mm", []), dtype=float).reshape(-1, 3)
    adjust, reports = classify_and_apply(patches, vsd, interface, pa)
    repaired_geom = Geometry(
        vsd_area_mm2=adjust["vsd_area_mm2"],
        rvot_min_radius_mm=float(adjust["rvot_min_radius_mm"]),
        rvot_ref_radius_mm=base_geom.rvot_ref_radius_mm,
    )
    repaired = solve(repaired_geom, ph, model)

    return {
        "available": True,
        "engine": model.name,
        "baseline": baseline,
        "repaired": repaired,
        "patches": reports,
        "vsd_covered_fraction": round(adjust["vsd_covered_fraction"], 3),
        "flow_paths": {
            "baseline": _flow_paths(analysis, baseline["pulmonary_flow_l_min"], baseline["systemic_flow_l_min"]),
            "repaired": _flow_paths(analysis, repaired["pulmonary_flow_l_min"], repaired["systemic_flow_l_min"]),
        },
        "disclaimer": "Educational lumped-parameter estimate; not validated for clinical decisions.",
    }
