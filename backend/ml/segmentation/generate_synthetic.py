"""Generate synthetic CHD phantoms for segmentation pretraining.

    python -m ml.segmentation.generate_synthetic --n 300

Each phantom varies defect size, pulmonary stenosis, aortic override, age (size),
and noise level. Pretraining on these teaches the network the topology of CHD hearts
(where a VSD lets LV and RV touch, how an overriding aorta sits) before it is
fine-tuned on the small real HVSMR-2.0 / ImageCHD datasets. It is a supplement to
real data, never a replacement: the phantom's image appearance is simplified.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import nibabel as nib
import numpy as np

from app.config import REPO_ROOT, get_settings
from app.services.phantom import generate_phantom, random_phantom_params


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "processed" / "synthetic")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    spacing = get_settings().working_spacing_mm
    records = []
    for i in range(args.n):
        params = random_phantom_params(rng, spacing)
        vol = generate_phantom(params)
        ip, lp = args.out / f"syn{i:04d}_image.nii.gz", args.out / f"syn{i:04d}_label.nii.gz"
        nib.save(nib.Nifti1Image(vol.image, vol.affine()), str(ip))
        nib.save(nib.Nifti1Image(vol.labels, vol.affine()), str(lp))
        records.append({"case": f"syn{i:04d}", "image": str(ip), "label": str(lp), "dataset": "synthetic",
                        "variant": params.variant, "shape": list(vol.shape)})
        if (i + 1) % 25 == 0 or i + 1 == args.n:
            print(f"  {i + 1}/{args.n}")
    random.Random(args.seed).shuffle(records)
    n_val = max(1, round(len(records) * args.val_fraction))
    manifest = {"dataset": "synthetic", "spacing_mm": spacing, "val": records[:n_val], "train": records[n_val:]}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {args.n} phantoms to {args.out}")


if __name__ == "__main__":
    main()
