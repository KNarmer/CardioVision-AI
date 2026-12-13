# Trained weights

Weights are not committed to git (they are large and specific to your training data).
The app looks here for:

| File | Produced by | Used for |
|---|---|---|
| `segmentation_best.pt` | `ml/segmentation/train.py` (copy your best run here) | AI segmentation of uploaded scans |
| `hemodynamics_pinn.pt` | `ml/hemodynamics/train_pinn.py` | Outflow pressure drop (used only if it passed validation) |
| `risk/*.json`, `risk/metadata.json` | `ml/risk/train_risk.py` | Educational outcome estimates |

Without these files the app still runs: phantoms come with exact labels, hemodynamics uses the
lumped-parameter model, and the outcome panel says no model is installed.
