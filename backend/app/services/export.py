"""Export the model (selected structures + virtual patches) for 3D printing or XR.

  * STL - single watertight-as-possible mesh for slicers / 3D printers
  * GLB - named, coloured parts for AR/VR viewers (Quest, Vision Pro via USDZ conversion)
  * OBJ - interchange with CAD tools
"""
from __future__ import annotations

import io
from pathlib import Path

import trimesh

from .mesh_generator import patch_mesh

FORMATS = {"stl": "model/stl", "glb": "model/gltf-binary", "obj": "text/plain"}


def export_model(mesh_dir: Path, structures: list[str], patches: list[list[list[float]]],
                 fmt: str = "stl", patch_thickness_mm: float = 0.6) -> tuple[bytes, str]:
    fmt = fmt.lower()
    if fmt not in FORMATS:
        raise ValueError(f"Unsupported export format '{fmt}'. Use one of {sorted(FORMATS)}.")
    scene = trimesh.Scene()
    for key in structures:
        path = mesh_dir / f"{key}.glb"
        if not path.exists():
            continue
        loaded = trimesh.load(path, force="mesh")
        scene.add_geometry(loaded, node_name=key, geom_name=key)
    for i, pts in enumerate(patches or []):
        scene.add_geometry(patch_mesh(pts, patch_thickness_mm), node_name=f"PATCH_{i}", geom_name=f"PATCH_{i}")
    if not scene.geometry:
        raise ValueError("Nothing to export: no matching structures or patches.")

    if fmt == "glb":
        data = scene.export(file_type="glb")
    else:
        combined = trimesh.util.concatenate(list(scene.dump()))
        buf = io.BytesIO()
        combined.export(buf, file_type=fmt)
        data = buf.getvalue()
    return (data if isinstance(data, bytes) else data.encode()), FORMATS[fmt]
