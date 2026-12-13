"""Convert raw datasets into training-ready NIfTI pairs on the app's working grid.

Inspect label values first (always do this for a new dataset):
    python -m ml.datasets.prepare inspect --raw ../data/raw/hvsmr2 --dataset hvsmr2

Then convert and write a manifest with a patient-level train/val split:
    python -m ml.datasets.prepare convert --raw ../data/raw/hvsmr2 --dataset hvsmr2 --version cropped

Output: ../data/processed/<dataset>/{case}_image.nii.gz, {case}_label.nii.gz, manifest.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml

from app.config import REPO_ROOT, get_settings
from app.services.volume_io import load_nifti_file

MAPS_FILE = Path(__file__).with_name("label_maps.yaml")


def load_spec(dataset: str) -> dict:
    specs = yaml.safe_load(MAPS_FILE.read_text())
    if dataset not in specs:
        raise SystemExit(f"Unknown dataset '{dataset}'. Known: {', '.join(specs)}")
    return specs[dataset]


def find_pairs(raw: Path, spec: dict, version: str | None) -> list[tuple[Path, Path]]:
    pattern = spec["image_glob"].format(version=version or spec.get("default_version", ""))
    suffix = spec.get("label_suffix")
    if not suffix:
        raise SystemExit("label_suffix is not set for this dataset in label_maps.yaml — inspect the "
                         "release and fill it in (e.g. '_label').")
    pairs = []
    for img in sorted(raw.glob(pattern)):
        name = img.name.replace(".nii.gz", "")
        if name.endswith(suffix) or "endpoint" in name:
            continue
        lab = img.with_name(f"{name}{suffix}.nii.gz")
        if lab.exists():
            pairs.append((img, lab))
    return pairs


def remap(labels: np.ndarray, mapping: dict) -> np.ndarray:
    out = np.zeros(labels.shape, dtype=np.uint8)
    for src, dst in mapping.items():
        out[labels == int(src)] = int(dst)
    return out


def cmd_inspect(args) -> None:
    spec = load_spec(args.dataset)
    pairs = find_pairs(args.raw, spec, args.version)
    print(f"Found {len(pairs)} image/label pairs.")
    seen: dict[int, int] = {}
    for _, lab in pairs[: args.limit]:
        vals, counts = np.unique(np.asarray(nib.load(str(lab)).dataobj), return_counts=True)
        for v, c in zip(vals.tolist(), counts.tolist()):
            seen[int(v)] = seen.get(int(v), 0) + int(c)
    print("Label values found (value: voxel count):")
    for v in sorted(seen):
        mapped = spec["map"].get(v, spec["map"].get(str(v), "UNMAPPED -> 0"))
        print(f"  {v:>5}: {seen[v]:>12,}   -> internal {mapped}")
    print(f"Map verified in label_maps.yaml: {spec.get('verified')}")


def cmd_convert(args) -> None:
    spec = load_spec(args.dataset)
    if not spec.get("verified") and not args.force_unverified:
        raise SystemExit("This dataset's label map is not verified. Run `inspect`, check the values "
                         "against the dataset documentation, then set verified: true in label_maps.yaml.")
    spacing = args.spacing or get_settings().working_spacing_mm
    out_dir = args.out or (REPO_ROOT / "data" / "processed" / args.dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = find_pairs(args.raw, spec, args.version)
    if not pairs:
        raise SystemExit(f"No image/label pairs found under {args.raw}.")

    records = []
    for img, lab in pairs:
        case = img.name.replace(".nii.gz", "")
        # Keep raw label values (e.g. 500, 820) as int32 until they are remapped.
        vol = load_nifti_file(img, spacing, lab, label_dtype=np.int32)
        labels = remap(vol.labels, {int(k): v for k, v in spec["map"].items()})
        aff = vol.affine()
        ip, lp = out_dir / f"{case}_image.nii.gz", out_dir / f"{case}_label.nii.gz"
        nib.save(nib.Nifti1Image(vol.image, aff), str(ip))
        nib.save(nib.Nifti1Image(labels, aff), str(lp))
        records.append({"case": case, "image": str(ip), "label": str(lp), "dataset": args.dataset,
                        "shape": list(vol.shape)})
        print(f"  {case}: {vol.shape}")

    random.Random(args.seed).shuffle(records)
    n_val = max(1, round(len(records) * args.val_fraction))
    manifest = {"dataset": args.dataset, "spacing_mm": spacing,
                "val": records[:n_val], "train": records[n_val:]}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {len(records)} cases ({len(records) - n_val} train / {n_val} val) to {out_dir}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("inspect", "convert"):
        p = sub.add_parser(name)
        p.add_argument("--raw", type=Path, required=True, help="folder with the extracted dataset")
        p.add_argument("--dataset", required=True, help="key in label_maps.yaml (hvsmr2, imagechd, ...)")
        p.add_argument("--version", default=None, help="HVSMR-2.0: orig | cropped | cropped_norm")
        if name == "inspect":
            p.add_argument("--limit", type=int, default=10)
        else:
            p.add_argument("--out", type=Path)
            p.add_argument("--spacing", type=float)
            p.add_argument("--val-fraction", type=float, default=0.2)
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--force-unverified", action="store_true")
    args = ap.parse_args(argv)
    (cmd_inspect if args.cmd == "inspect" else cmd_convert)(args)


if __name__ == "__main__":
    main()
