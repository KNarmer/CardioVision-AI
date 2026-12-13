"""Clinical risk estimates (operative time, ICU stay, complication probability).

IMPORTANT: no risk model ships with this repository, and none is invented. There is
no public pediatric CHD outcomes dataset suitable for this. The module stays
"unavailable" until you train it on your own properly governed, de-identified data:

    python -m ml.risk.train_risk --csv path/to/outcomes.csv

See ``ml/risk/template.csv`` for the expected columns. Outputs are educational
estimates with the cross-validated error reported alongside every prediction.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..config import get_settings

FEATURES = [
    "age_months", "weight_kg", "vsd_diameter_mm", "rvot_gradient_mmhg", "qp_qs",
    "rv_lv_pressure_ratio", "prior_surgery", "dx_vsd", "dx_tof", "dx_other",
]
TARGETS = {
    "operative_minutes": "regression",
    "icu_days": "regression",
    "major_complication": "classification",
}


def risk_dir() -> Path:
    return get_settings().models_dir / "risk"


def encode(inputs: dict) -> np.ndarray:
    dx = str(inputs.get("diagnosis", "other")).lower()
    row = {
        "age_months": inputs.get("age_months"),
        "weight_kg": inputs.get("weight_kg"),
        "vsd_diameter_mm": inputs.get("vsd_diameter_mm", 0.0),
        "rvot_gradient_mmhg": inputs.get("rvot_gradient_mmhg", 0.0),
        "qp_qs": inputs.get("qp_qs", 1.0),
        "rv_lv_pressure_ratio": inputs.get("rv_lv_pressure_ratio", 0.3),
        "prior_surgery": float(bool(inputs.get("prior_surgery", False))),
        "dx_vsd": float(dx == "vsd"),
        "dx_tof": float(dx == "tof"),
        "dx_other": float(dx not in ("vsd", "tof")),
    }
    return np.array([[np.nan if row[f] is None else float(row[f]) for f in FEATURES]], dtype=float)


def status() -> dict:
    meta_path = risk_dir() / "metadata.json"
    if not meta_path.exists():
        return {
            "available": False,
            "reason": ("No risk model trained. This repository does not ship one, because no public "
                       "pediatric CHD outcomes dataset exists to train it responsibly. Train on your own "
                       "governed data with ml/risk/train_risk.py."),
        }
    meta = json.loads(meta_path.read_text())
    return {"available": True, **meta}


def predict(inputs: dict) -> dict:
    st = status()
    if not st["available"]:
        return st
    import xgboost as xgb
    x = encode(inputs)
    dm = xgb.DMatrix(x, feature_names=FEATURES)
    results = {}
    for target, task in st["targets"].items():
        booster = xgb.Booster()
        booster.load_model(str(risk_dir() / f"{target}.json"))
        pred = float(booster.predict(dm)[0])
        contribs = booster.predict(dm, pred_contribs=True)[0]
        top = sorted(zip(FEATURES, contribs[:-1]), key=lambda t: -abs(t[1]))[:4]
        results[target] = {
            "task": task,
            "value": round(pred, 3),
            "cv_metric": st["metrics"].get(target),
            "top_factors": [{"feature": f, "contribution": round(float(c), 3)} for f, c in top],
        }
    return {
        "available": True,
        "predictions": results,
        "n_training_cases": st.get("n_samples"),
        "disclaimer": "Educational estimate from a locally trained model; not for clinical decisions.",
    }
