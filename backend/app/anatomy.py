"""Single source of truth for anatomical labels.

The internal label scheme matches HVSMR-2.0 (Pace et al., Sci Data 2024):
1=LV, 2=RV, 3=LA, 4=RA, 5=AO, 6=PA, 7=SVC, 8=IVC.
Other datasets are remapped into this scheme by ``ml/datasets/label_maps.yaml``.

Derived structures (not segmented directly):
  - ``VSD``: the interface where LV and RV blood pools touch (no septum between them).
  - ``CONDUCTION_ZONE``: heuristic caution zone on the VSD rim (see services/danger_zones.py).
  - ``UNCERTAIN``: regions where the segmentation model is not confident.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Structure:
    label: int
    key: str
    name: str
    color: str          # hex, used by the frontend
    oxygenated: bool    # anatomical default (red vs. blue blood pathway)


STRUCTURES: tuple[Structure, ...] = (
    Structure(1, "LV", "Left ventricle", "#d9534f", True),
    Structure(2, "RV", "Right ventricle", "#4a74c9", False),
    Structure(3, "LA", "Left atrium", "#e8826f", True),
    Structure(4, "RA", "Right atrium", "#6f93d8", False),
    Structure(5, "AO", "Aorta", "#c0392b", True),
    Structure(6, "PA", "Pulmonary artery", "#2e5aa8", False),
    Structure(7, "SVC", "Superior vena cava", "#8aa6e0", False),
    Structure(8, "IVC", "Inferior vena cava", "#8aa6e0", False),
)

DERIVED = {
    "VSD": {"name": "Ventricular septal defect (derived)", "color": "#f2c14e"},
    "CONDUCTION_ZONE": {"name": "Conduction caution zone (heuristic)", "color": "#ff3df5"},
    "UNCERTAIN": {"name": "Low-confidence segmentation", "color": "#ff9f1c"},
    "PATCH": {"name": "Virtual patch", "color": "#e9ecef"},
}

BY_KEY = {s.key: s for s in STRUCTURES}
BY_LABEL = {s.label: s for s in STRUCTURES}
NUM_CLASSES = len(STRUCTURES) + 1  # + background


def label_of(key: str) -> int:
    return BY_KEY[key].label


def structure_catalog() -> list[dict]:
    """Serializable list for the frontend legend."""
    items = [
        {"key": s.key, "label": s.label, "name": s.name, "color": s.color,
         "oxygenated": s.oxygenated, "derived": False}
        for s in STRUCTURES
    ]
    items += [{"key": k, "label": None, "name": v["name"], "color": v["color"],
               "oxygenated": None, "derived": True} for k, v in DERIVED.items()]
    return items
