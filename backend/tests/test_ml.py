"""Training pipelines run end to end (tiny settings). Skipped when torch/MONAI are absent."""
import csv

import numpy as np
import pytest


def test_risk_training_roundtrip(tmp_path, monkeypatch):
    """Uses RANDOM numbers only to exercise the code path — not a real model."""
    from app.services import risk_engine
    from ml.risk.train_risk import main as train

    rng = np.random.default_rng(0)
    path = tmp_path / "fake.csv"
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["age_months", "weight_kg", "diagnosis", "prior_surgery", "vsd_diameter_mm",
                    "rvot_gradient_mmhg", "qp_qs", "rv_lv_pressure_ratio", "operative_minutes",
                    "icu_days", "major_complication"])
        for _ in range(60):
            w.writerow([rng.uniform(1, 60), rng.uniform(3, 20), rng.choice(["vsd", "tof"]), 0,
                        rng.uniform(0, 12), rng.uniform(0, 80), rng.uniform(0.8, 3), rng.uniform(0.2, 1),
                        rng.uniform(120, 300), rng.uniform(1, 10), int(rng.random() < 0.2)])
    out = tmp_path / "risk"
    train(["--csv", str(path), "--out", str(out), "--rounds", "20"])
    monkeypatch.setattr(risk_engine, "risk_dir", lambda: out)
    res = risk_engine.predict({"age_months": 12, "weight_kg": 9, "diagnosis": "tof"})
    assert res["available"] and "icu_days" in res["predictions"]


def test_pinn_residuals_finite():
    torch = pytest.importorskip("torch")
    from app.services.hemodynamics.pinn import StenosisPINN, loss_fn
    model = StenosisPINN(width=16, depth=2)
    losses = loss_fn(model, n_interior=64, n_boundary=16)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()


def test_pinn_operators_exact_for_poiseuille():
    """A fresh PINN is exactly Poiseuille flow in a straight tube: zero residuals, correct drop."""
    torch = pytest.importorskip("torch")
    from app.services.hemodynamics.pinn import Z_HALF, StenosisPINN, dimensionless_pressure_drop, residuals
    model = StenosisPINN(width=16, depth=2)
    n = 500
    xi = torch.rand(n) * 0.98 + 0.01
    z = (torch.rand(n) * 2 - 1) * Z_HALF
    cont, mr, mz = residuals(model, xi, z, torch.zeros(n), torch.full((n,), 2.0))
    for r in (cont, mr, mz):
        assert float(r.abs().max()) < 1e-5
    assert dimensionless_pressure_drop(model, 0.0, 2.0) == pytest.approx(8 / 100 * 2 * Z_HALF, rel=1e-4)


def test_unvalidated_pinn_is_not_used(tmp_path):
    torch = pytest.importorskip("torch")
    from app.services.hemodynamics.pinn import StenosisPINN, load_pinn
    path = tmp_path / "p.pt"
    torch.save({"model": StenosisPINN(16, 2).state_dict(), "config": {"width": 16, "depth": 2},
                "metrics": {"poiseuille_rel_error": 0.9}}, path)
    assert load_pinn(path) is None  # app falls back to the lumped model


def test_segmentation_model_builds():
    pytest.importorskip("monai")
    torch = pytest.importorskip("torch")
    from app.services.segmentation import build_model
    model = build_model({"init_filters": 8})  # GroupNorm needs >= 8 channels
    out = model(torch.zeros(1, 1, 32, 32, 32))
    assert out.shape == (1, 9, 32, 32, 32)
