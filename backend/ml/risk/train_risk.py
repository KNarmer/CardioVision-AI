"""Train the educational risk models on YOUR OWN de-identified outcomes data.

    python -m ml.risk.train_risk --csv path/to/outcomes.csv

CSV columns: see ``ml/risk/template.csv``.
  features: age_months, weight_kg, diagnosis (vsd | tof | other), prior_surgery (0/1),
            vsd_diameter_mm, rvot_gradient_mmhg, qp_qs, rv_lv_pressure_ratio
  targets : operative_minutes, icu_days (regression), major_complication (0/1)
Any target column may be missing or blank; models are trained only for targets with data.

Data governance: only use data you are authorised to use (IRB approval / data-use
agreement), de-identified, and stored securely. Do not commit it to git.

Each model's 5-fold cross-validated error is stored and shown next to every prediction.
With fewer than ~200 cases the models will be unreliable; the script warns you.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import KFold

from app.services.risk_engine import FEATURES, TARGETS, encode, risk_dir

MIN_CASES = 30
RECOMMENDED_CASES = 200


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rounds", type=int, default=300)
    args = ap.parse_args(argv)
    out = args.out or risk_dir()
    out.mkdir(parents=True, exist_ok=True)

    rows = read_rows(args.csv)
    X = np.vstack([encode({**r, "prior_surgery": to_float(r.get("prior_surgery")) or 0,
                           **{k: to_float(r.get(k)) for k in FEATURES if k in r}}) for r in rows])
    if len(rows) < RECOMMENDED_CASES:
        print(f"WARNING: only {len(rows)} cases. Models need roughly {RECOMMENDED_CASES}+ to be meaningful.")

    trained, metrics = {}, {}
    for target, task in TARGETS.items():
        y = np.array([to_float(r.get(target)) for r in rows], dtype=float)
        keep = ~np.isnan(y)
        if keep.sum() < MIN_CASES:
            print(f"skip {target}: {int(keep.sum())} labelled cases (< {MIN_CASES})")
            continue
        Xt, yt = X[keep], y[keep]
        params = {"max_depth": 3, "eta": 0.05, "subsample": 0.8, "colsample_bytree": 0.8,
                  "objective": "binary:logistic" if task == "classification" else "reg:squarederror"}
        # Cross-validated error, so users see how trustworthy each estimate is.
        scores = []
        for tr, te in KFold(5, shuffle=True, random_state=0).split(Xt):
            b = xgb.train(params, xgb.DMatrix(Xt[tr], yt[tr], feature_names=FEATURES), args.rounds)
            p = b.predict(xgb.DMatrix(Xt[te], feature_names=FEATURES))
            if task == "classification":
                if len(np.unique(yt[te])) > 1:
                    scores.append(roc_auc_score(yt[te], p))
            else:
                scores.append(mean_absolute_error(yt[te], p))
        booster = xgb.train(params, xgb.DMatrix(Xt, yt, feature_names=FEATURES), args.rounds)
        booster.save_model(str(out / f"{target}.json"))
        name = "cv_auc" if task == "classification" else "cv_mae"
        metrics[target] = {name: round(float(np.mean(scores)), 4) if scores else None}
        trained[target] = task
        print(f"{target}: {name} = {metrics[target][name]}  (n={int(keep.sum())})")

    if not trained:
        raise SystemExit("No target had enough labelled cases; nothing saved.")
    (out / "metadata.json").write_text(json.dumps({
        "targets": trained, "metrics": metrics, "features": FEATURES, "n_samples": len(rows),
        "source_csv_name": args.csv.name,
    }, indent=2))
    print(f"Saved models to {out}")


if __name__ == "__main__":
    main()
