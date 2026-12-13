# Training on free GPUs (Kaggle / Colab)

Everything below runs on Kaggle's free tier (about 30 GPU hours a week, 12-hour sessions) or Colab.
All commands run from `backend/`.

## Kaggle notebook setup

Turn on **Settings → Accelerator → GPU** and **Internet** (needs a verified phone number), then:

```python
!git clone https://github.com/KNarmer/CardioVision-AI.git
%cd CardioVision-AI/backend
!pip install -q -r requirements.txt monai
import os
os.environ["CARDIOVISION_DATA_DIR"] = "/kaggle/working/data"
os.environ["CARDIOVISION_MODELS_DIR"] = "/kaggle/working/models"
!python ../scripts/download_datasets.py hvsmr2
```

Set `CARDIOVISION_DATA_DIR` before the download, or pass explicit paths, so data lands under `/kaggle/working`.

## Step 1 — pretrain on synthetic phantoms (~1–2 GPU hours)

```bash
python -m ml.segmentation.generate_synthetic --n 300
python -m ml.segmentation.train --manifest ../data/processed/synthetic/manifest.json \
    --name synthetic --epochs 60
```

## Step 2 — fine-tune on HVSMR-2.0 (~6–10 GPU hours)

```bash
python -m ml.datasets.prepare convert --raw ../data/raw/hvsmr2 --dataset hvsmr2 --version cropped
python -m ml.segmentation.train --manifest ../data/processed/hvsmr2/manifest.json \
    --init ../models/segmentation_synthetic_best.pt --name hvsmr2 --epochs 300
```

Add `--manifest ../data/processed/imagechd/manifest.json` (a second flag) to train on MRI and CT together.

**When the 12-hour session ends:** save the notebook version so `/kaggle/working/models` is kept, attach
that output as input to the next session, copy `segmentation_hvsmr2_last.pt` back into the models folder,
and rerun the same command with `--resume`. It continues from the last epoch with the optimizer state
and best score intact.

On a small GPU, lower memory with `--roi 64 64 64 --batch-size 1`.

## Step 3 — use the model in the app

```bash
cp ../models/segmentation_hvsmr2_best.pt ../models/segmentation_best.pt
```

Download that file to your machine's `models/` folder. Uploaded scans now get an **Run AI segmentation**
button; results include a low-confidence overlay from Monte Carlo dropout (8 passes by default; set
`CARDIOVISION_MC_DROPOUT_PASSES=2` on a CPU-only machine).

What "good" looks like: published whole-heart CHD segmentation reaches mean Dice around 0.8–0.9 on
HVSMR-style data. Check the per-structure Dice the trainer prints, especially PA and the small vessels,
and always look at the slice overlay before trusting a segmentation.

## Hemodynamic PINN (optional)

```bash
python -m ml.hemodynamics.train_pinn --iters 20000
```

The trainer prints two checks: error against the exact Poiseuille solution, and the ratio to the
Young–Tsai empirical stenosis model. The app **only uses PINN weights that pass both**; otherwise it
keeps the lumped-parameter model automatically. Adding CFD data from the Vascular Model Repository
(`--cfd-csv`, see DATASETS.md) is the way to make it genuinely better than the lumped model.

**Current status (honest):** the PINN's equations are verified exact (a test checks zero residual on
the analytical Poiseuille solution), but short CPU runs during development (3,000 iterations) did
**not** pass validation — the network did not learn the stenosis pressure drop. Separated jet flow at
Re up to 1,000 is a known hard case for PINNs. Things to try, in order:
1. Train much longer on a GPU (`--iters 50000`) and watch the two validation numbers.
2. Narrow the problem: in `pinn.py` set `LOG_RE_RANGE = (1.5, 2.5)` and `SEVERITY_RANGE = (0.0, 0.5)`.
3. Add CFD data with `--cfd-csv` — even a few dozen VMR stenoses anchor the solution.
4. If it still will not validate, train a data-driven surrogate (e.g. a graph neural network) directly
   on VMR CFD results instead; the `PINNStenosisModel.gradient()` interface is what the app calls, so
   any model that implements it can be dropped in.

Until then the lumped model is the engine, and it already gives the right direction and order of
magnitude for VSD and outflow repairs.

## Risk models

Only with your own governed, de-identified outcomes data:

```bash
python -m ml.risk.train_risk --csv /secure/path/outcomes.csv
```

Columns are in `ml/risk/template.csv`. The trainer warns below ~200 cases and stores the
cross-validated error, which the app shows next to every estimate.
