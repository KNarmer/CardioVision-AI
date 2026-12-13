"""Case lifecycle: list, create (demo/upload), segment, process, meshes, slices."""
from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response

from ..config import get_settings
from ..schemas import DemoCaseRequest
from ..services import segmentation
from ..services.phantom import PhantomParams, generate_phantom
from ..services.slices import AXES, slice_corners, slice_png
from ..services.volume_io import load_upload
from .deps import get_store, require_case

router = APIRouter(prefix="/api/cases", tags=["cases"])

MAX_UPLOAD_BYTES = 1_000_000_000  # 1 GB


@router.get("")
def list_cases():
    return get_store().list()


@router.post("/demo")
def create_demo(req: DemoCaseRequest):
    overrides = {"age_years": req.age_years, "spacing_mm": get_settings().working_spacing_mm}
    if req.vsd_diameter_mm is not None:
        overrides["vsd_diameter_mm"] = req.vsd_diameter_mm
    if req.pa_stenosis_ratio is not None:
        overrides["pa_stenosis_ratio"] = req.pa_stenosis_ratio
    try:
        params = PhantomParams.preset(req.variant, **overrides)
    except ValueError as e:
        raise HTTPException(400, str(e))
    vol = generate_phantom(params)
    store = get_store()
    name = req.name or f"Phantom — {req.variant.upper()} (age {req.age_years:g} y)"
    case_id = store.create(vol, name=name, source="phantom", age_years=req.age_years)
    store.process(case_id)
    return store.summary(case_id)


@router.post("/upload")
async def upload_case(
    background: BackgroundTasks,
    image: UploadFile = File(..., description=".nii, .nii.gz, or .zip of a DICOM series"),
    labels: UploadFile | None = File(None, description="Optional label map (.nii.gz, HVSMR-2.0 scheme)"),
    name: str = Form("Uploaded case"),
    age_years: float | None = Form(None),
):
    payload = await image.read()
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File too large.")
    label_payload = await labels.read() if labels is not None else None
    try:
        vol = load_upload(image.filename or "upload", payload, get_settings().working_spacing_mm, label_payload)
    except ValueError as e:
        raise HTTPException(400, str(e))
    store = get_store()
    case_id = store.create(vol, name=name, source="upload", age_years=age_years)
    if vol.labels is not None:
        store.process(case_id)
    return store.summary(case_id)


@router.get("/models/segmentation")
def segmentation_status():
    return segmentation.model_status()


@router.get("/{case_id}")
def get_case(case_id: str):
    require_case(case_id)
    return get_store().summary(case_id)


@router.delete("/{case_id}")
def delete_case(case_id: str):
    require_case(case_id)
    get_store().delete(case_id)
    return {"deleted": case_id}


@router.post("/{case_id}/segment")
def run_segmentation(case_id: str, passes: int | None = Query(None, ge=1, le=32)):
    require_case(case_id)
    store = get_store()
    try:
        vol = store.volume(case_id)
        labels, uncertainty = segmentation.segment(vol.image, passes=passes)
    except segmentation.SegmentationUnavailable as e:
        raise HTTPException(409, str(e))
    store.save_labels(case_id, labels, uncertainty)
    store.process(case_id)
    return store.summary(case_id)


@router.post("/{case_id}/process")
def reprocess(case_id: str):
    require_case(case_id)
    try:
        get_store().process(case_id)
    except ValueError as e:
        raise HTTPException(409, str(e))
    return get_store().summary(case_id)


@router.get("/{case_id}/meshes/{key}.glb")
def get_mesh(case_id: str, key: str):
    require_case(case_id)
    path = get_store().path(case_id) / "meshes" / f"{key}.glb"
    if not key.replace("_", "").isalnum() or not path.exists():
        raise HTTPException(404, f"No mesh '{key}' for this case.")
    return FileResponse(path, media_type="model/gltf-binary")


@router.get("/{case_id}/slice/{axis}/{index}.png")
def get_slice(case_id: str, axis: str, index: int, overlay: bool = True):
    require_case(case_id)
    if axis not in AXES:
        raise HTTPException(400, f"axis must be one of {list(AXES)}")
    vol = get_store().volume(case_id)
    return Response(slice_png(vol, axis, index, overlay), media_type="image/png")


@router.get("/{case_id}/slice/{axis}/{index}")
def get_slice_geometry(case_id: str, axis: str, index: int):
    require_case(case_id)
    if axis not in AXES:
        raise HTTPException(400, f"axis must be one of {list(AXES)}")
    vol = get_store().volume(case_id)
    return slice_corners(vol, axis, index)
