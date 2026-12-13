# CardioVision AI

A browser-based 3D surgical rehearsal tool for pediatric congenital heart disease. It turns a cardiac
MRI or CT into an interactive heart, lets a surgeon draw a virtual repair, and shows how the estimated
physiology changes — before anyone enters the operating room.

> **Research, surgical-rehearsal and education software. Not a medical device.** See [DISCLAIMER.md](DISCLAIMER.md).

![Tetralogy of Fallot phantom with a VSD patch and outflow patch](docs/images/repair.png)

## What it does

- **3D heart from a scan** — NIfTI or zipped DICOM in, one surface per structure out (LV, RV, LA, RA,
  aorta, pulmonary artery, SVC, IVC), coloured by structure or by oxygenation.
- **Check against the scan** — slide the original image through the model to confirm the segmentation.
- **Cut away** — a section plane to look inside at the septum and outflow tract.
- **Automatic findings** — VSD size, narrowest pulmonary outflow, vessel calibres, chamber volumes.
- **Draw-to-patch** — click around a defect to place a patch; it is drawn with a suture line.
- **Instant physiology** — Qp:Qs, shunt direction, RV pressure, outflow gradient, before vs. after the repair,
  with animated flow in the great arteries.
- **Conduction caution zone** — warns when a patch's suture line runs close to the postero-inferior VSD rim.
- **Growth preview** — age the child forward: native tissue grows, patches and conduits do not.
- **Family view** — a plain-language mode for explaining the heart and the repair to parents.
- **Case conference** — share a link; notes, patches and pointers sync live, with optional "follow my view".
- **Export** — STL for 3D printing, GLB for AR/VR headsets, OBJ for CAD.
- **AI segmentation** (after training) — MONAI SegResNet with a low-confidence overlay from Monte Carlo dropout.

## Quick start

Needs Python 3.11+ and Node 20+.

```bash
make setup        # creates .venv, installs backend + frontend
make dev          # backend on :8000, web app on :5173
```

Open http://localhost:5173. Three demo cases (Tetralogy of Fallot, VSD, normal) are created on first
start, so everything works before you download any data. Without `make`:

```bash
python -m venv .venv && .venv/bin/pip install -r backend/requirements-dev.txt
cd backend && ../.venv/bin/uvicorn app.main:app --reload       # terminal 1
cd frontend && npm install && npm run dev                       # terminal 2
```

API documentation: http://localhost:8000/docs · Tests: `make test`

## Data and training

| Need | Read |
|---|---|
| Which datasets, and downloading them | [docs/DATASETS.md](docs/DATASETS.md) |
| Training on free Kaggle/Colab GPUs | [docs/TRAINING.md](docs/TRAINING.md) |
| How the code fits together, and where to change things | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |

```bash
python scripts/download_datasets.py --list
python scripts/download_datasets.py hvsmr2
```

## Repository layout

```
backend/    FastAPI service, processing pipeline, ML training code, tests
frontend/   React + Three.js workbench
scripts/    dataset downloader and registry
docs/       datasets, training, architecture
models/     trained weights go here (not committed)
data/       cases and datasets (not committed)
```

## Licence

Apache 2.0 — see [LICENSE](LICENSE). Datasets keep their own licences; cite them as listed in
`scripts/datasets.yaml`.
