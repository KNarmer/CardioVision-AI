"""Train the MONAI segmentation model (pediatric CHD whole-heart, 8 structures).

Typical sequence (see docs/TRAINING.md):
  1. Pretrain on synthetic phantoms:
       python -m ml.segmentation.train --manifest ../data/processed/synthetic/manifest.json \
           --epochs 60 --name synthetic
  2. Fine-tune on real CHD data starting from step 1:
       python -m ml.segmentation.train --manifest ../data/processed/hvsmr2/manifest.json \
           --init ../models/segmentation_synthetic_best.pt --epochs 300 --name hvsmr2
  3. Promote the best model for the app:
       cp ../models/segmentation_hvsmr2_best.pt ../models/segmentation_best.pt

Kaggle/Colab sessions end after ~12 h: ``--resume`` continues from
``models/segmentation_<name>_last.pt`` (optimizer, epoch and best score included).
Several ``--manifest`` flags can be combined (e.g. HVSMR-2.0 + ImageCHD).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.transforms import (AsDiscrete, Compose, EnsureChannelFirstd, EnsureTyped, LoadImaged,
                              RandAdjustContrastd, RandAffined, RandBiasFieldd, RandCropByPosNegLabeld,
                              RandGaussianNoised, RandGaussianSmoothd, ScaleIntensityRangePercentilesd,
                              SpatialPadd)
from monai.utils import set_determinism

from app.anatomy import NUM_CLASSES, STRUCTURES
from app.config import get_settings
from app.services.segmentation import DEFAULT_MODEL_CONFIG, build_model

CONFIG_FILE = Path(__file__).with_name("config.yaml")


def transforms(roi, samples, train: bool):
    keys = ["image", "label"]
    base = [
        LoadImaged(keys),
        EnsureChannelFirstd(keys),
        # Matches app.services.segmentation.preprocess (0.5-99.5 percentile -> [0, 1]).
        ScaleIntensityRangePercentilesd("image", lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True),
        SpatialPadd(keys, spatial_size=roi),
    ]
    if not train:
        return Compose(base + [EnsureTyped(keys)])
    aug = [
        RandCropByPosNegLabeld(keys, label_key="label", spatial_size=roi, pos=2, neg=1, num_samples=samples),
        # No flips: left/right and anterior/posterior carry anatomical meaning (LV vs RV).
        RandAffined(keys, prob=0.5, rotate_range=(0.25, 0.25, 0.25), scale_range=(0.15, 0.15, 0.15),
                    mode=("bilinear", "nearest"), padding_mode="border"),
        # Pediatric imaging realism: noise, low contrast, motion-like blur, MRI bias field.
        RandGaussianNoised("image", prob=0.3, std=0.05),
        RandAdjustContrastd("image", prob=0.3, gamma=(0.7, 1.5)),
        RandGaussianSmoothd("image", prob=0.2, sigma_x=(0.5, 1.5), sigma_y=(0.5, 1.5), sigma_z=(0.5, 1.5)),
        RandBiasFieldd("image", prob=0.2, coeff_range=(0.0, 0.3)),
        EnsureTyped(keys),
    ]
    return Compose(base + aug)


def load_records(manifests: list[Path]) -> tuple[list[dict], list[dict]]:
    train, val = [], []
    for m in manifests:
        data = json.loads(Path(m).read_text())
        train += [{"image": r["image"], "label": r["label"]} for r in data["train"]]
        val += [{"image": r["image"], "label": r["label"]} for r in data["val"]]
    if not train or not val:
        raise SystemExit("Manifests must contain both train and val cases.")
    return train, val


def main(argv=None):
    cfg = yaml.safe_load(CONFIG_FILE.read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, action="append", required=True)
    ap.add_argument("--name", default="run", help="checkpoint name suffix")
    ap.add_argument("--epochs", type=int, default=cfg["epochs"])
    ap.add_argument("--roi", type=int, nargs=3, default=cfg["roi_size"])
    ap.add_argument("--batch-size", type=int, default=cfg["batch_size"])
    ap.add_argument("--lr", type=float, default=cfg["learning_rate"])
    ap.add_argument("--val-every", type=int, default=cfg["val_every"])
    ap.add_argument("--init", type=Path, help="initialise weights from a checkpoint (fine-tuning)")
    ap.add_argument("--resume", action="store_true", help="continue from the _last checkpoint")
    ap.add_argument("--cache-rate", type=float, default=cfg["cache_rate"])
    ap.add_argument("--num-workers", type=int, default=cfg["num_workers"])
    ap.add_argument("--max-train-steps", type=int, default=0, help="debug: stop each epoch early")
    args = ap.parse_args(argv)

    set_determinism(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_dir = get_settings().models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    best_path = models_dir / f"segmentation_{args.name}_best.pt"
    last_path = models_dir / f"segmentation_{args.name}_last.pt"

    model_cfg = {**DEFAULT_MODEL_CONFIG, **cfg["model"], "roi_size": list(args.roi),
                 "spacing_mm": get_settings().working_spacing_mm, "num_classes": NUM_CLASSES}
    model = build_model(model_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    use_amp = bool(cfg["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_epoch, best_dice = 0, -1.0

    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start_epoch, best_dice = state["epoch"] + 1, state["best_dice"]
        print(f"Resumed from epoch {start_epoch}, best Dice {best_dice:.4f}")
    elif args.init:
        state = torch.load(args.init, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        print(f"Initialised from {args.init}")

    train_files, val_files = load_records(args.manifest)
    print(f"{len(train_files)} train / {len(val_files)} val volumes on {device}")
    train_ds = CacheDataset(train_files, transforms(args.roi, cfg["samples_per_volume"], True),
                            cache_rate=args.cache_rate, num_workers=args.num_workers)
    val_ds = CacheDataset(val_files, transforms(args.roi, 1, False), cache_rate=args.cache_rate,
                          num_workers=args.num_workers)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=1, num_workers=args.num_workers)

    loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
    dice = DiceMetric(include_background=False, reduction="mean_batch")
    post_pred = AsDiscrete(argmax=True, to_onehot=NUM_CLASSES)
    post_label = AsDiscrete(to_onehot=NUM_CLASSES)

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, running, steps = time.time(), 0.0, 0
        for batch in train_loader:
            x, y = batch["image"].to(device), batch["label"].to(device)
            opt.zero_grad()
            with torch.autocast(device.type, enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += float(loss)
            steps += 1
            if args.max_train_steps and steps >= args.max_train_steps:
                break
        sched.step()
        print(f"epoch {epoch + 1}/{args.epochs}  loss {running / max(steps, 1):.4f}  ({time.time() - t0:.0f}s)",
              flush=True)

        metrics = {}
        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            model.eval()
            dice.reset()
            with torch.no_grad():
                for batch in val_loader:
                    x, y = batch["image"].to(device), batch["label"].to(device)
                    with torch.autocast(device.type, enabled=use_amp):
                        out = sliding_window_inference(x, args.roi, 2, model, overlap=0.25)
                    preds = [post_pred(o) for o in decollate_batch(out)]
                    labels = [post_label(l) for l in decollate_batch(y)]
                    dice(y_pred=preds, y=labels)
            per_class = dice.aggregate().cpu().numpy()
            mean_dice = float(np.nanmean(per_class))
            metrics = {"mean_dice": mean_dice,
                       "per_class_dice": {s.key: round(float(d), 4) for s, d in zip(STRUCTURES, per_class)},
                       "epoch": epoch + 1}
            print(f"  val mean Dice {mean_dice:.4f}  " +
                  "  ".join(f"{k} {v:.3f}" for k, v in metrics["per_class_dice"].items()))
            if mean_dice > best_dice:
                best_dice = mean_dice
                torch.save({"model": model.state_dict(), "config": model_cfg, "metrics": metrics,
                            "trained_on": [str(m) for m in args.manifest]}, best_path)
                print(f"  new best -> {best_path}")

        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "epoch": epoch, "best_dice": best_dice, "config": model_cfg}, last_path)

    print(f"Done. Best mean Dice {best_dice:.4f}. To use it in the app:\n"
          f"  cp {best_path} {models_dir / get_settings().segmentation_checkpoint}")


if __name__ == "__main__":
    main()
