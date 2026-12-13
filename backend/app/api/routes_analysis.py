"""Surgical what-if tools: hemodynamics, growth, danger zones, risk, export."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from ..schemas import ExportRequest, GrowthRequest, HemodynamicsRequest, PatchCheckRequest, RiskRequest
from ..services import risk_engine
from ..services.danger_zones import check_patch_proximity
from ..services.export import export_model
from ..services.growth import project_growth
from ..services.hemodynamics.service import simulate
from ..services.mesh_generator import patch_geometry
from .deps import get_store, require_case

router = APIRouter(prefix="/api", tags=["analysis"])


def _age(case_id: str, override: float | None) -> float:
    if override is not None:
        return override
    age = get_store().meta(case_id).get("age_years")
    return float(age) if age is not None else 1.0


@router.post("/cases/{case_id}/hemodynamics")
def hemodynamics(case_id: str, req: HemodynamicsRequest):
    require_case(case_id)
    analysis = get_store().analysis(case_id)
    if not analysis:
        raise HTTPException(409, "Case has not been processed yet.")
    try:
        return simulate(analysis, _age(case_id, req.age_years), req.patches, req.physiology)
    except ValueError as e:
        raise HTTPException(400, str(e))


@router.post("/cases/{case_id}/growth")
def growth(case_id: str, req: GrowthRequest):
    require_case(case_id)
    analysis = get_store().analysis(case_id)
    vessels = analysis.get("measurements", {}).get("vessels", {})
    native = {}
    for key in ("AO", "PA"):
        if vessels.get(key):
            native[f"{key}_reference"] = 2 * vessels[key]["reference_radius_mm"]
            native[f"{key}_narrowest"] = 2 * vessels[key]["min_radius_mm"]
    vsd = analysis.get("vsd", {})
    if vsd.get("present"):
        native["VSD"] = vsd["equivalent_diameter_mm"]
    patch_area = sum(patch_geometry(p)["area_mm2"] for p in req.patches) if req.patches else None
    current = _age(case_id, req.current_age_years)
    return project_growth(current, req.target_age_years, native_diameters_mm=native,
                          fixed_conduit_diameter_mm=req.fixed_conduit_diameter_mm,
                          patch_area_mm2=patch_area)


@router.get("/cases/{case_id}/danger-zones")
def danger_zones(case_id: str):
    require_case(case_id)
    return get_store().analysis(case_id).get("conduction_zone", {"present": False})


@router.post("/cases/{case_id}/patch/check")
def patch_check(case_id: str, req: PatchCheckRequest):
    require_case(case_id)
    zone = get_store().analysis(case_id).get("conduction_zone", {"present": False})
    try:
        geom = patch_geometry(req.points)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"geometry": {k: v for k, v in geom.items() if k != "ordered_points_mm"},
            "conduction": check_patch_proximity(req.points, zone)}


@router.get("/risk/status")
def risk_status():
    return risk_engine.status()


@router.post("/cases/{case_id}/risk")
def risk(case_id: str, req: RiskRequest):
    require_case(case_id)
    inputs = req.model_dump()
    # Fill imaging-derived features from the case if the user left them blank.
    analysis = get_store().analysis(case_id)
    if analysis:
        hemo = simulate(analysis, _age(case_id, None))
        base = hemo.get("baseline", {}) if hemo.get("available") else {}
        vsd = analysis.get("vsd", {})
        defaults = {
            "vsd_diameter_mm": vsd.get("equivalent_diameter_mm", 0.0) if vsd.get("present") else 0.0,
            "rvot_gradient_mmhg": base.get("rvot_peak_gradient_mmhg"),
            "qp_qs": base.get("qp_qs"),
            "rv_lv_pressure_ratio": base.get("rv_lv_pressure_ratio"),
        }
        for k, v in defaults.items():
            if inputs.get(k) is None:
                inputs[k] = v
    if inputs.get("age_months") is None:
        inputs["age_months"] = _age(case_id, None) * 12.0
    return risk_engine.predict(inputs)


@router.post("/cases/{case_id}/export")
def export(case_id: str, req: ExportRequest):
    require_case(case_id)
    store = get_store()
    structures = req.structures or [m["key"] for m in store.mesh_manifest(case_id) if not m["derived"]]
    try:
        data, media = export_model(store.path(case_id) / "meshes", structures, req.patches,
                                   req.format, req.patch_thickness_mm)
    except ValueError as e:
        raise HTTPException(400, str(e))
    filename = f"cardiovision_{case_id}.{req.format.lower()}"
    return Response(data, media_type=media, headers={"Content-Disposition": f'attachment; filename="{filename}"'})
