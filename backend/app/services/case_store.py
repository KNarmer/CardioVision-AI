"""On-disk case storage and the processing pipeline.

Layout per case (``data/cases/<case_id>/``):
    meta.json         name, source, age, spacing, shape, timestamps, status
    image.nii.gz      working-grid image (RAS, isotropic)
    labels.nii.gz     label map (HVSMR-2.0 scheme), if available
    analysis.json     VSD, vessel measurements, conduction zone, uncertainty summary
    meshes/*.glb      one surface per structure + derived overlays
    meshes/manifest.json
"""
from __future__ import annotations

import json
import re
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..anatomy import structure_catalog
from ..config import get_settings
from .danger_zones import conduction_zone
from .defects import FACE6, derive_vsd
from .measurements import measure_case
from .mesh_generator import build_structure_meshes
from .volume import Volume
from .volume_io import load_case_volume, save_volume

_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class CaseNotFound(KeyError):
    pass


def _strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


class CaseStore:
    def __init__(self, root: Path | None = None):
        self.root = root or get_settings().cases_dir
        self.root.mkdir(parents=True, exist_ok=True)

    # -- paths ---------------------------------------------------------------
    def path(self, case_id: str) -> Path:
        if not _ID_RE.match(case_id):
            raise CaseNotFound(case_id)
        p = self.root / case_id
        if not p.exists():
            raise CaseNotFound(case_id)
        return p

    def exists(self, case_id: str) -> bool:
        try:
            self.path(case_id)
            return True
        except CaseNotFound:
            return False

    # -- read ----------------------------------------------------------------
    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.root.iterdir()):
            mp = d / "meta.json"
            if mp.exists():
                out.append(json.loads(mp.read_text()))
        return sorted(out, key=lambda m: m.get("created", ""), reverse=True)

    def meta(self, case_id: str) -> dict:
        return json.loads((self.path(case_id) / "meta.json").read_text())

    def analysis(self, case_id: str) -> dict:
        p = self.path(case_id) / "analysis.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def volume(self, case_id: str) -> Volume:
        meta = self.meta(case_id)
        return load_case_volume(self.path(case_id), float(meta["spacing_mm"]))

    def mesh_manifest(self, case_id: str) -> list[dict]:
        p = self.path(case_id) / "meshes" / "manifest.json"
        return json.loads(p.read_text()) if p.exists() else []

    def delete(self, case_id: str) -> None:
        shutil.rmtree(self.path(case_id))

    # -- write ---------------------------------------------------------------
    def create(self, vol: Volume, name: str, source: str, age_years: float | None = None,
               case_id: str | None = None) -> str:
        case_id = case_id or uuid.uuid4().hex[:10]
        folder = self.root / case_id
        folder.mkdir(parents=True, exist_ok=True)
        save_volume(vol, folder)
        meta = {
            "id": case_id,
            "name": name,
            "source": source,
            "age_years": age_years if age_years is not None else vol.meta.get("age_years"),
            "spacing_mm": vol.spacing,
            "shape": list(vol.shape),
            "extent_mm": vol.extent_mm,
            "has_labels": vol.labels is not None,
            "created": datetime.now(timezone.utc).isoformat(),
            "status": "stored",
            "source_meta": vol.meta,
        }
        self._write_meta(case_id, meta)
        return case_id

    def _write_meta(self, case_id: str, meta: dict) -> None:
        (self.root / case_id / "meta.json").write_text(json.dumps(meta, indent=2, default=str))

    def update_meta(self, case_id: str, **changes) -> dict:
        meta = self.meta(case_id)
        meta.update(changes)
        self._write_meta(case_id, meta)
        return meta

    def save_labels(self, case_id: str, labels: np.ndarray, uncertainty: np.ndarray | None = None) -> None:
        vol = self.volume(case_id)
        vol.labels = labels.astype(np.uint8)
        save_volume(vol, self.path(case_id))
        if uncertainty is not None:
            np.save(self.path(case_id) / "uncertainty.npy", uncertainty.astype(np.float16))
        self.update_meta(case_id, has_labels=True)

    # -- pipeline ------------------------------------------------------------
    def process(self, case_id: str) -> dict:
        """Analyse labels and (re)build all meshes. Requires labels."""
        settings = get_settings()
        vol = self.volume(case_id)
        if vol.labels is None:
            raise ValueError("Case has no segmentation yet. Run segmentation first.")

        vsd = derive_vsd(vol)
        zone = conduction_zone(vsd, vol)
        measurements = measure_case(vol)

        extra: dict[str, np.ndarray] = {}
        if vsd.get("present"):
            from scipy import ndimage
            extra["VSD"] = ndimage.binary_dilation(vsd["_mask"], structure=FACE6)
        if zone.get("present"):
            extra["CONDUCTION_ZONE"] = zone["_mask"]

        unc_path = self.path(case_id) / "uncertainty.npy"
        uncertainty_summary = None
        if unc_path.exists():
            unc = np.load(unc_path).astype(np.float32)
            uncertain = unc > settings.uncertainty_threshold
            if uncertain.any():
                extra["UNCERTAIN"] = uncertain
            uncertainty_summary = {
                "threshold": settings.uncertainty_threshold,
                "uncertain_fraction_of_foreground": round(
                    float(uncertain.sum() / max((vol.labels > 0).sum(), 1)), 4),
            }

        manifest = build_structure_meshes(vol, self.path(case_id) / "meshes",
                                          settings.mesh_smoothing_iterations, extra)
        (self.path(case_id) / "meshes" / "manifest.json").write_text(json.dumps(manifest, indent=2))

        analysis = {
            "vsd": _strip_private(vsd),
            "conduction_zone": _strip_private(zone),
            "measurements": measurements,
            "uncertainty": uncertainty_summary,
        }
        (self.path(case_id) / "analysis.json").write_text(json.dumps(analysis, default=float))
        self.update_meta(case_id, status="ready", processed=datetime.now(timezone.utc).isoformat())
        return analysis

    def summary(self, case_id: str) -> dict:
        """Everything the frontend needs to open a case (minus large point lists)."""
        meta = self.meta(case_id)
        analysis = self.analysis(case_id)
        vsd = {k: v for k, v in analysis.get("vsd", {}).items()
               if k not in ("rim_points_mm", "interface_points_mm")}
        zone = analysis.get("conduction_zone", {})
        return {
            "meta": meta,
            "structures": structure_catalog(),
            "meshes": self.mesh_manifest(case_id),
            "vsd": vsd,
            "conduction_zone": {k: v for k, v in zone.items() if k != "points_mm"},
            "measurements": analysis.get("measurements", {}),
            "uncertainty": analysis.get("uncertainty"),
        }
