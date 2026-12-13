"""Request bodies for the API (responses are plain dicts documented in docs/API.md)."""
from __future__ import annotations

from pydantic import BaseModel, Field

Point = list[float]          # [x, y, z] in scene-frame millimetres
PatchPoints = list[Point]    # closed loop picked on the surface


class DemoCaseRequest(BaseModel):
    variant: str = Field("tof", description="normal | vsd | tof")
    age_years: float = Field(1.0, ge=0.0, le=18.0)
    vsd_diameter_mm: float | None = Field(None, ge=0.0, le=25.0)
    pa_stenosis_ratio: float | None = Field(None, ge=0.2, le=1.0)
    name: str | None = None


class HemodynamicsRequest(BaseModel):
    patches: list[PatchPoints] = []
    physiology: dict = Field(default_factory=dict,
                             description="Overrides, e.g. {'pa_systolic_mmhg': 30, 'cardiac_output_l_min': 2.1}")
    age_years: float | None = None


class GrowthRequest(BaseModel):
    target_age_years: float = Field(..., ge=0.0, le=18.0)
    current_age_years: float | None = None
    fixed_conduit_diameter_mm: float | None = Field(None, gt=0)
    patches: list[PatchPoints] = []


class PatchCheckRequest(BaseModel):
    points: PatchPoints


class RiskRequest(BaseModel):
    age_months: float | None = None
    weight_kg: float | None = None
    diagnosis: str = "other"
    prior_surgery: bool = False
    # Imaging/physiology features; filled from the case analysis if omitted.
    vsd_diameter_mm: float | None = None
    rvot_gradient_mmhg: float | None = None
    qp_qs: float | None = None
    rv_lv_pressure_ratio: float | None = None


class ExportRequest(BaseModel):
    format: str = "stl"
    structures: list[str] = []
    patches: list[PatchPoints] = []
    patch_thickness_mm: float = Field(0.6, gt=0, le=5)
