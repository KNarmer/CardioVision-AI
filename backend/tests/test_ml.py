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


def test_segmentation_model_builds():
    pytest.importorskip("monai")
    torch = pytest.importorskip("torch")
    from app.services.segmentation import build_model
    model = build_model({"init_filters": 8})  # GroupNorm needs >= 8 channels
    out = model(torch.zeros(1, 1, 32, 32, 32))
    assert out.shape == (1, 9, 32, 32, 32)
