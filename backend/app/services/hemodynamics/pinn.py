"""Physics-informed neural network (PINN) for flow through a stenosed vessel.

Problem (dimensionless, steady, axisymmetric, incompressible Navier-Stokes):
  * lengths scaled by the reference radius R0, velocity by the mean inlet velocity U,
    pressure by rho*U^2;
  * wall radius  R(z; s) = 1 - s * exp(-(z / sigma)^2)   (Gaussian stenosis, severity s);
  * inputs  (xi, z, s, log10 Re)  with  xi = r / R(z)  in [0, 1];
  * outputs (u_r, u_z, p).

Boundary conditions are built into the network output (hard constraints):
  * no-slip at the wall and symmetry on the axis: u_z and u_r carry a (1 - xi^2) factor,
    u_r also carries xi;
  * a parabolic inlet profile and p = 0 at the outlet are enforced softly.

One trained network covers a range of severities and Reynolds numbers, so a pressure
drop query costs two forward passes (inlet vs outlet centreline pressure) — fast
enough for interactive patch editing.

Validation status: the PINN is checked against Poiseuille flow (s = 0) in the tests.
It must be benchmarked against full CFD (e.g. Vascular Model Repository SimVascular
results) before its numbers are trusted over the lumped model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

SIGMA = 1.0         # stenosis half-width (in reference radii)
Z_HALF = 4.0        # domain z in [-Z_HALF, Z_HALF]
SEVERITY_RANGE = (0.0, 0.7)
LOG_RE_RANGE = (1.5, 3.0)   # Re ~ 30 .. 1000 (steady-laminar regime)


def wall_radius(z: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    return 1.0 - s * torch.exp(-(z / SIGMA) ** 2)


class StenosisPINN(nn.Module):
    def __init__(self, width: int = 96, depth: int = 6):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(4, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, 3)]
        self.net = nn.Sequential(*layers)
        # Start from the exact straight-tube (Poiseuille) solution: with a zero output layer
        # the residuals are exactly zero at severity 0 (checked in tests), so training only
        # has to learn the stenosis-induced correction.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, xi, z, s, log_re):
        x = torch.stack([xi, z / Z_HALF, s / SEVERITY_RANGE[1], log_re - 2.25], dim=-1)
        raw = self.net(x)
        R = wall_radius(z, s)
        wall = 1.0 - xi ** 2
        # Mean axial velocity scales as 1/R^2 (mass conservation); the net learns corrections.
        u_z = wall * (2.0 / R ** 2 + raw[..., 0])
        u_r = xi * wall * raw[..., 1]
        # Straight-tube Poiseuille pressure (dp/dz = -8/Re) is built in; the network learns
        # only the stenosis-induced deviation, which is O(1) rather than O(1/Re).
        p = (8.0 / 10.0 ** log_re) * (Z_HALF - z) + raw[..., 2]
        return u_r, u_z, p


def _grad(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


def residuals(model: StenosisPINN, xi, z, s, log_re):
    """Navier-Stokes residuals in cylindrical coordinates via the (xi, z) mapping."""
    xi = xi.requires_grad_(True)
    z = z.requires_grad_(True)
    u_r, u_z, p = model(xi, z, s, log_re)
    R = wall_radius(z, s)
    dR_dz = _grad(R, z)
    r = xi * R

    def d_dr(f):   # chain rule: d/dr = (1/R) d/dxi
        return _grad(f, xi) / R

    def d_dz(f):   # d/dz at fixed r = d/dz|xi - (xi R'/R) d/dxi
        return _grad(f, z) - xi * dR_dz / R * _grad(f, xi)

    re = 10.0 ** log_re
    ur_r, ur_z = d_dr(u_r), d_dz(u_r)
    uz_r, uz_z = d_dr(u_z), d_dz(u_z)
    p_r, p_z = d_dr(p), d_dz(p)
    r_safe = r.clamp_min(1e-3)
    lap_ur = d_dr(ur_r) + ur_r / r_safe + d_dz(ur_z) - u_r / r_safe ** 2
    lap_uz = d_dr(uz_r) + uz_r / r_safe + d_dz(uz_z)

    cont = ur_r + u_r / r_safe + uz_z
    mom_r = u_r * ur_r + u_z * ur_z + p_r - lap_ur / re
    mom_z = u_r * uz_r + u_z * uz_z + p_z - lap_uz / re
    return cont, mom_r, mom_z


def sample_batch(n: int, device="cpu"):
    xi = torch.sqrt(torch.rand(n, device=device)) * 0.98 + 0.01  # area-uniform-ish
    z = (torch.rand(n, device=device) * 2 - 1) * Z_HALF
    s = torch.rand(n, device=device) * (SEVERITY_RANGE[1] - SEVERITY_RANGE[0]) + SEVERITY_RANGE[0]
    lr = torch.rand(n, device=device) * (LOG_RE_RANGE[1] - LOG_RE_RANGE[0]) + LOG_RE_RANGE[0]
    return xi, z, s, lr


def loss_fn(model: StenosisPINN, n_interior: int = 2048, n_boundary: int = 512, device="cpu") -> dict:
    xi, z, s, lr = sample_batch(n_interior, device)
    cont, mr, mz = residuals(model, xi, z, s, lr)
    l_pde = (cont ** 2).mean() + (mr ** 2).mean() + (mz ** 2).mean()

    # Inlet: fully developed parabolic profile (mean velocity 1 at R = 1).
    xi_b, _, s_b, lr_b = sample_batch(n_boundary, device)
    z_in = torch.full_like(xi_b, -Z_HALF)
    ur_in, uz_in, _ = model(xi_b, z_in, s_b, lr_b)
    l_in = ((uz_in - 2.0 * (1 - xi_b ** 2)) ** 2).mean() + (ur_in ** 2).mean()

    # Outlet: zero gauge pressure on the centreline region.
    z_out = torch.full_like(xi_b, Z_HALF)
    _, _, p_out = model(xi_b * 0.3, z_out, s_b, lr_b)
    l_out = (p_out ** 2).mean()

    return {"total": l_pde + 5.0 * l_in + l_out, "pde": l_pde, "inlet": l_in, "outlet": l_out}


@torch.no_grad()
def dimensionless_pressure_drop(model: StenosisPINN, severity: float, log_re: float) -> float:
    t = lambda v: torch.tensor([v], dtype=torch.float32)
    _, _, p_in = model(t(0.0), t(-Z_HALF), t(severity), t(log_re))
    _, _, p_out = model(t(0.0), t(Z_HALF), t(severity), t(log_re))
    return float(p_in - p_out)


def young_tsai_drop(severity: float, log_re: float) -> float:
    """Dimensionless stenosis pressure drop from the Young & Tsai (1973) empirical model.

    dP / (rho U^2) = Kv / Re_D + (Kt / 2) (A0/A1 - 1)^2,
    Kv = 32 (La / D0) (A0/A1)^2,  Kt = 1.52,  La ~ 0.83 L + 1.64 D1.
    Used as an independent order-of-magnitude benchmark, not as ground truth.
    """
    area_ratio = 1.0 / (1.0 - severity) ** 2
    la_over_d0 = 0.83 * (2 * SIGMA / 2) + 1.64 * (1.0 - severity)
    kv = 32.0 * la_over_d0 * area_ratio ** 2
    re_d = 2.0 * 10 ** log_re
    return kv / re_d + 0.5 * 1.52 * (area_ratio - 1.0) ** 2


def validation_metrics(model: StenosisPINN) -> dict:
    """Poiseuille check (s=0) and Young-Tsai comparison (s=0.5) across the Re range."""
    lrs = torch.linspace(LOG_RE_RANGE[0], LOG_RE_RANGE[1], 5).tolist()
    pois = []
    ratios = []
    for lr in lrs:
        ref = 8.0 / 10 ** lr * (2 * Z_HALF)
        pois.append(abs(dimensionless_pressure_drop(model, 0.0, lr) - ref) / ref)
        excess = dimensionless_pressure_drop(model, 0.5, lr) - dimensionless_pressure_drop(model, 0.0, lr)
        ratios.append(excess / young_tsai_drop(0.5, lr))
    return {"poiseuille_rel_error": float(sum(pois) / len(pois)),
            "young_tsai_ratio_min": float(min(ratios)), "young_tsai_ratio_max": float(max(ratios))}


def passes_validation(metrics: dict) -> bool:
    """The app only uses PINN weights that pass both sanity checks."""
    return (metrics.get("poiseuille_rel_error", 1e9) < 0.25
            and 0.4 <= metrics.get("young_tsai_ratio_min", 0) and metrics.get("young_tsai_ratio_max", 1e9) <= 2.5)


@dataclass
class PINNStenosisModel:
    """Drop-in replacement for LumpedStenosisModel when trained weights exist."""
    model: StenosisPINN
    name: str = "pinn"

    def gradient(self, q_l_min, g, ph):
        from .physics import MMHG, bernoulli_gradient_mmhg
        r0 = g.rvot_ref_radius_mm / 1000.0
        q_peak = q_l_min / 60000.0 * ph.peak_to_mean_flow
        u = q_peak / (math.pi * r0 ** 2)
        re = ph.blood_density * u * r0 / ph.blood_viscosity  # radius-based, as in training
        sev = float(min(max(1.0 - g.rvot_min_radius_mm / g.rvot_ref_radius_mm, 0.0), SEVERITY_RANGE[1]))
        lr = float(min(max(math.log10(max(re, 1.0)), LOG_RE_RANGE[0]), LOG_RE_RANGE[1]))
        dp_hat = dimensionless_pressure_drop(self.model, sev, lr) - dimensionless_pressure_drop(self.model, 0.0, lr)
        dp = max(dp_hat, 0.0) * ph.blood_density * u ** 2 / MMHG
        _, v_peak = bernoulli_gradient_mmhg(q_l_min, g.rvot_min_radius_mm, ph.peak_to_mean_flow)
        return dp, v_peak


def load_pinn(path, require_validation: bool = True) -> StenosisPINN | None:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        return None
    if require_validation and not passes_validation(state.get("metrics", {})):
        return None  # fall back to the lumped model
    cfg = state.get("config", {})
    model = StenosisPINN(width=cfg.get("width", 96), depth=cfg.get("depth", 6))
    model.load_state_dict(state["model"])
    model.eval()
    return model
