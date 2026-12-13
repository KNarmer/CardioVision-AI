"""MONAI segmentation: model definition, checkpoint I/O, and inference with uncertainty.

The same ``build_model`` and ``preprocess`` are used by ``ml/segmentation/train.py``,
so training and the app can never disagree on architecture or intensity handling.

Uncertainty: Monte Carlo dropout. Dropout stays active at inference; we run N
stochastic passes and report the per-voxel standard deviation of the foreground
probability. High values mark regions a human should check (motion blur, thin walls).

Requires the optional ML extras (``pip install -r requirements-ml.txt``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from ..anatomy import NUM_CLASSES
from ..config import get_settings

DEFAULT_MODEL_CONFIG = {
    "arch": "SegResNet",
    "init_filters": 16,
    "dropout_prob": 0.2,
    "roi_size": [96, 96, 96],
    "spacing_mm": 0.8,
    "num_classes": NUM_CLASSES,
}


class SegmentationUnavailable(RuntimeError):
    """Raised when torch/MONAI or trained weights are missing."""


def _import_ml():
    try:
        import torch  # noqa: F401
        import monai  # noqa: F401
    except ImportError as e:
        raise SegmentationUnavailable(
            "Segmentation needs PyTorch and MONAI: pip install -r backend/requirements-ml.txt") from e


def build_model(cfg: dict | None = None):
    _import_ml()
    from monai.networks.nets import SegResNet
    cfg = {**DEFAULT_MODEL_CONFIG, **(cfg or {})}
    return SegResNet(spatial_dims=3, in_channels=1, out_channels=cfg["num_classes"],
                     init_filters=cfg["init_filters"], dropout_prob=cfg["dropout_prob"])


def preprocess(image: np.ndarray) -> np.ndarray:
    """Percentile intensity normalisation to [0, 1] (robust for both MRI and CT)."""
    lo, hi = np.percentile(image, [0.5, 99.5])
    return np.clip((image - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)


def checkpoint_path() -> Path:
    s = get_settings()
    return s.models_dir / s.segmentation_checkpoint


def model_status() -> dict:
    path = checkpoint_path()
    try:
        _import_ml()
        ml_ok = True
    except SegmentationUnavailable:
        ml_ok = False
    info = {"ml_installed": ml_ok, "checkpoint": str(path.name), "checkpoint_found": path.exists()}
    if path.exists() and ml_ok:
        import torch
        state = torch.load(path, map_location="cpu", weights_only=False)
        info["config"] = state.get("config", {})
        info["metrics"] = state.get("metrics", {})
    info["available"] = ml_ok and path.exists()
    return info


def load_model(device: str = "cpu"):
    _import_ml()
    import torch
    path = checkpoint_path()
    if not path.exists():
        raise SegmentationUnavailable(
            f"No trained segmentation weights at models/{path.name}. Train one with "
            "ml/segmentation/train.py (see docs/DATASETS.md), or open a demo phantom case.")
    state = torch.load(path, map_location=device, weights_only=False)
    cfg = {**DEFAULT_MODEL_CONFIG, **state.get("config", {})}
    model = build_model(cfg)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    return model, cfg


def _enable_dropout(model) -> None:
    import torch
    for m in model.modules():
        if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout3d)):
            m.train()


def keep_largest_components(labels: np.ndarray) -> np.ndarray:
    """Per class, keep the largest connected component (removes stray islands)."""
    out = np.zeros_like(labels)
    for c in np.unique(labels):
        if c == 0:
            continue
        lab, n = ndimage.label(labels == c)
        if n == 0:
            continue
        sizes = ndimage.sum(np.ones_like(lab), lab, index=range(1, n + 1))
        out[lab == (int(np.argmax(sizes)) + 1)] = c
    return out


def segment(image: np.ndarray, passes: int | None = None, device: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels uint8, uncertainty float32) for an image on the working grid."""
    _import_ml()
    import torch
    from monai.inferers import sliding_window_inference

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(device)
    passes = passes or get_settings().mc_dropout_passes
    x = torch.from_numpy(preprocess(image))[None, None].to(device)

    probs_sum = None
    fg_sq_sum = None
    fg_sum = None
    with torch.no_grad():
        for i in range(max(1, passes)):
            if passes > 1:
                _enable_dropout(model)
            logits = sliding_window_inference(x, cfg["roi_size"], sw_batch_size=1, predictor=model, overlap=0.25)
            probs = torch.softmax(logits, dim=1)[0]
            fg = 1.0 - probs[0]
            probs_sum = probs if probs_sum is None else probs_sum + probs
            fg_sum = fg if fg_sum is None else fg_sum + fg
            fg_sq_sum = fg ** 2 if fg_sq_sum is None else fg_sq_sum + fg ** 2

    n = max(1, passes)
    mean_probs = (probs_sum / n).cpu().numpy()
    labels = mean_probs.argmax(axis=0).astype(np.uint8)
    labels = keep_largest_components(labels)
    var = (fg_sq_sum / n - (fg_sum / n) ** 2).clamp_min(0).cpu().numpy()
    uncertainty = np.sqrt(var).astype(np.float32)
    return labels, uncertainty
