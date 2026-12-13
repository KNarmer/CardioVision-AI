"""Lumped-parameter physiology for a VSD +/- right ventricular outflow obstruction.

Unknown: mean shunt flow Q_sh through the VSD (positive = left-to-right).

    Qp       = Qs + Q_sh                                     (pulmonary flow)
    dP_RVOT  = 4 v_peak^2 + Poiseuille(Qp)                   (simplified Bernoulli + viscous)
    P_RV     = P_PA + dP_RVOT                                (peak systolic)
    dP_VSD   = P_LV - P_RV
    Q_sh     = sign(dP) * Cd * A_vsd * sqrt(2 |dP| / rho) * duty   (orifice equation)

Q_sh appears on both sides, so we solve f(Q_sh) = 0 by bisection (f is monotonic).
A large unrestrictive defect drives P_RV toward P_LV automatically; a tight RVOT
with a big VSD produces right-to-left shunting, as in Tetralogy of Fallot.

Every constant is an editable, documented default — these are teaching-grade
estimates, not patient-calibrated predictions.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

MMHG = 133.322  # Pa per mmHg


@dataclass
class Physiology:
    age_years: float = 1.0
    cardiac_output_l_min: float | None = None  # None -> cardiac index x BSA for age
    lv_systolic_mmhg: float | None = None      # None -> age-based default
    pa_systolic_mmhg: float = 25.0             # downstream of the RVOT (normal PVR)
    blood_density: float = 1060.0              # kg/m^3
    blood_viscosity: float = 3.5e-3            # Pa*s
    vsd_discharge_coeff: float = 0.7
    shunt_duty: float = 0.3                    # mean / peak shunt flow over a cycle
    peak_to_mean_flow: float = 2.5             # peak systolic / mean flow

    def resolved(self) -> "Physiology":
        from ..growth import cardiac_output_l_min
        p = Physiology(**asdict(self))
        if p.cardiac_output_l_min is None:
            p.cardiac_output_l_min = round(cardiac_output_l_min(p.age_years), 3)
        if p.lv_systolic_mmhg is None:
            p.lv_systolic_mmhg = round(min(115.0, 80.0 + 2.5 * p.age_years), 1)
        return p


@dataclass
class Geometry:
    vsd_area_mm2: float              # 0 if no defect / fully closed
    rvot_min_radius_mm: float        # narrowest point between RV and PA branches
    rvot_ref_radius_mm: float
    rvot_length_mm: float = 15.0     # length used for the viscous term


def bernoulli_gradient_mmhg(q_l_min: float, radius_mm: float, peak_factor: float) -> tuple[float, float]:
    area = math.pi * (radius_mm / 1000.0) ** 2
    v_peak = (q_l_min / 60000.0) / area * peak_factor
    return 4.0 * v_peak ** 2, v_peak


def poiseuille_gradient_mmhg(q_l_min: float, radius_mm: float, length_mm: float, mu: float) -> float:
    r = radius_mm / 1000.0
    dp = 8.0 * mu * (length_mm / 1000.0) * (q_l_min / 60000.0) / (math.pi * r ** 4)
    return dp / MMHG


class LumpedStenosisModel:
    """Default RVOT gradient model: simplified Bernoulli + Poiseuille."""
    name = "lumped"

    def gradient(self, q_l_min: float, g: Geometry, ph: Physiology) -> tuple[float, float]:
        bern, v_peak = bernoulli_gradient_mmhg(q_l_min, g.rvot_min_radius_mm, ph.peak_to_mean_flow)
        visc = poiseuille_gradient_mmhg(q_l_min, max(g.rvot_min_radius_mm, 0.5), g.rvot_length_mm,
                                        ph.blood_viscosity)
        # Only the obstruction counts: subtract what a normal-calibre vessel would show.
        base, _ = bernoulli_gradient_mmhg(q_l_min, g.rvot_ref_radius_mm, ph.peak_to_mean_flow)
        return max(0.0, bern + visc - base), v_peak


def solve(g: Geometry, ph: Physiology, stenosis_model=None) -> dict:
    ph = ph.resolved()
    model = stenosis_model or LumpedStenosisModel()
    qs = float(ph.cardiac_output_l_min)
    p_lv = float(ph.lv_systolic_mmhg)
    a_vsd = max(g.vsd_area_mm2, 0.0) / 1e6  # m^2

    def state(q_sh: float) -> dict:
        qp = max(qs + q_sh, 1e-6)
        grad, v_peak = model.gradient(qp, g, ph)
        p_rv = ph.pa_systolic_mmhg + grad
        return {"qp": qp, "grad": grad, "v_peak": v_peak, "p_rv": p_rv}

    def orifice_flow(p_rv: float) -> float:
        dp = (p_lv - p_rv) * MMHG
        q_peak = ph.vsd_discharge_coeff * a_vsd * math.sqrt(2.0 * abs(dp) / ph.blood_density)
        return math.copysign(q_peak * ph.shunt_duty * 60000.0, dp)  # L/min

    if a_vsd <= 0:
        q_sh = 0.0
    else:
        lo, hi = -0.9 * qs, 6.0 * qs
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            f = mid - orifice_flow(state(mid)["p_rv"])
            if f > 0:
                hi = mid
            else:
                lo = mid
        q_sh = 0.5 * (lo + hi)

    st = state(q_sh)
    direction = "none" if abs(q_sh) < 0.01 else ("left-to-right" if q_sh > 0 else "right-to-left")
    return {
        "systemic_flow_l_min": round(qs, 3),
        "pulmonary_flow_l_min": round(st["qp"], 3),
        "qp_qs": round(st["qp"] / qs, 2),
        "shunt_flow_l_min": round(q_sh, 3),
        "shunt_direction": direction,
        "lv_systolic_mmhg": round(p_lv, 1),
        "rv_systolic_mmhg": round(st["p_rv"], 1),
        "rv_lv_pressure_ratio": round(st["p_rv"] / p_lv, 2),
        "rvot_peak_gradient_mmhg": round(st["grad"], 1),
        "rvot_peak_velocity_m_s": round(st["v_peak"], 2),
        "vsd_area_mm2": round(g.vsd_area_mm2, 1),
        "rvot_min_diameter_mm": round(2 * g.rvot_min_radius_mm, 2),
        "engine": model.name,
        "physiology": asdict(ph),
    }
