"""Loading scans (NIfTI or DICOM) into the canonical working grid, and saving cases."""
from __future__ import annotations

import io
import tempfile
import zipfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from .volume import Volume


def _resample(data: np.ndarray, zooms: tuple[float, ...], target: float, order: int) -> np.ndarray:
    factors = [z / target for z in zooms[:3]]
    if np.allclose(factors, 1.0, atol=1e-3):
        return data
    return ndimage.zoom(data, factors, order=order, mode="nearest", grid_mode=True)


def nifti_to_volume(img: nib.Nifti1Image, target_spacing: float,
                    label_img: nib.Nifti1Image | None = None, label_dtype=np.uint8) -> Volume:
    """Reorient to RAS and resample to isotropic ``target_spacing``.

    ``label_dtype``: keep the default uint8 for labels already in the internal scheme;
    pass np.int32 when raw dataset values (e.g. 500, 820) still need remapping.
    """
    canon = nib.as_closest_canonical(img)
    zooms = canon.header.get_zooms()[:3]
    data = np.asarray(canon.get_fdata(dtype=np.float32))
    if data.ndim == 4:  # take first frame of 4D cine data
        data = data[..., 0]
    image = _resample(data, zooms, target_spacing, order=1).astype(np.float32)

    labels = None
    if label_img is not None:
        lcanon = nib.as_closest_canonical(label_img)
        ldata = np.asarray(lcanon.dataobj).astype(np.int32)
        if ldata.ndim == 4:
            ldata = ldata[..., 0]
        labels = _resample(ldata, lcanon.header.get_zooms()[:3], target_spacing, order=0)
        labels = _match_shape(labels, image.shape)
        if label_dtype == np.uint8 and labels.max() > 255:
            raise ValueError("Label values exceed 255; this label map needs remapping to the "
                             "internal scheme first (see ml/datasets/prepare.py).")
        labels = labels.astype(label_dtype)

    meta = {"source_spacing_mm": [float(z) for z in zooms], "source_shape": list(data.shape)}
    return Volume(image=image, spacing=target_spacing, labels=labels, meta=meta)


def _match_shape(arr: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Crop/pad ``arr`` to ``shape`` (zoom rounding can differ by one voxel)."""
    out = np.zeros(shape, dtype=arr.dtype)
    sl = tuple(slice(0, min(a, b)) for a, b in zip(arr.shape, shape))
    out[sl] = arr[sl]
    return out


def load_nifti_file(path: Path, target_spacing: float, label_path: Path | None = None,
                    label_dtype=np.uint8) -> Volume:
    img = nib.load(str(path))
    lab = nib.load(str(label_path)) if label_path else None
    return nifti_to_volume(img, target_spacing, lab, label_dtype=label_dtype)


def load_dicom_series(folder: Path, target_spacing: float) -> Volume:
    """Read a single DICOM series from a folder into a Volume.

    Slices are sorted by their position along the slice normal. Pixel values are
    rescaled with RescaleSlope/Intercept. DICOM patient space (LPS) is converted
    to RAS for NIfTI.
    """
    import pydicom

    files = [p for p in folder.rglob("*") if p.is_file()]
    slices = []
    for p in files:
        try:
            ds = pydicom.dcmread(str(p), force=True)
        except Exception:
            continue
        if not hasattr(ds, "ImagePositionPatient") or not hasattr(ds, "pixel_array"):
            continue
        slices.append(ds)
    if len(slices) < 2:
        raise ValueError("No usable DICOM series found (need at least 2 slices with position data).")

    # Keep the largest series if several are mixed together.
    by_series: dict[str, list] = {}
    for ds in slices:
        by_series.setdefault(str(getattr(ds, "SeriesInstanceUID", "0")), []).append(ds)
    slices = max(by_series.values(), key=len)

    orient = np.array(slices[0].ImageOrientationPatient, dtype=float)
    row, col = orient[:3], orient[3:]
    normal = np.cross(row, col)
    slices.sort(key=lambda d: float(np.dot(normal, np.array(d.ImagePositionPatient, dtype=float))))

    stack = []
    for ds in slices:
        arr = ds.pixel_array.astype(np.float32)
        arr = arr * float(getattr(ds, "RescaleSlope", 1.0)) + float(getattr(ds, "RescaleIntercept", 0.0))
        stack.append(arr.T)  # (cols, rows) so axis0 follows the row direction
    data = np.stack(stack, axis=-1)

    ps = [float(v) for v in slices[0].PixelSpacing]  # [row spacing, col spacing]
    p0 = np.array(slices[0].ImagePositionPatient, dtype=float)
    p1 = np.array(slices[1].ImagePositionPatient, dtype=float)
    dz = float(np.linalg.norm(p1 - p0)) or float(getattr(slices[0], "SliceThickness", 1.0))

    aff_lps = np.eye(4)
    aff_lps[:3, 0] = row * ps[1]
    aff_lps[:3, 1] = col * ps[0]
    aff_lps[:3, 2] = normal * dz
    aff_lps[:3, 3] = p0
    lps_to_ras = np.diag([-1.0, -1.0, 1.0, 1.0])
    img = nib.Nifti1Image(data, lps_to_ras @ aff_lps)
    vol = nifti_to_volume(img, target_spacing)
    vol.meta["modality"] = str(getattr(slices[0], "Modality", "unknown"))
    return vol


def load_upload(filename: str, payload: bytes, target_spacing: float,
                label_payload: bytes | None = None) -> Volume:
    """Accept .nii/.nii.gz (optionally with a label file) or a .zip of DICOM files."""
    name = filename.lower()
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        if name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(payload)) as zf:
                _safe_extract(zf, tmpdir)
            return load_dicom_series(tmpdir, target_spacing)
        if name.endswith(".nii") or name.endswith(".nii.gz"):
            # Name the temp files by content (gzip magic bytes), not by what the user called them.
            img_path = tmpdir / f"image{_nifti_suffix(payload)}"
            img_path.write_bytes(payload)
            lab_path = None
            if label_payload:
                lab_path = tmpdir / f"labels{_nifti_suffix(label_payload)}"
                lab_path.write_bytes(label_payload)
            return load_nifti_file(img_path, target_spacing, lab_path)
    raise ValueError("Unsupported file type. Upload .nii, .nii.gz, or a .zip of DICOM files.")


def _nifti_suffix(payload: bytes) -> str:
    return ".nii.gz" if payload[:2] == b"\x1f\x8b" else ".nii"


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    """Extract without allowing paths that escape ``dest`` (zip-slip)."""
    dest = dest.resolve()
    for member in zf.infolist():
        target = (dest / member.filename).resolve()
        if not str(target).startswith(str(dest)):
            raise ValueError("Zip contains an unsafe path.")
    zf.extractall(dest)


def save_volume(vol: Volume, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(vol.image.astype(np.float32), vol.affine()), str(folder / "image.nii.gz"))
    if vol.labels is not None:
        nib.save(nib.Nifti1Image(vol.labels.astype(np.uint8), vol.affine()), str(folder / "labels.nii.gz"))


def load_case_volume(folder: Path, spacing: float) -> Volume:
    img = nib.load(str(folder / "image.nii.gz"))
    image = np.asarray(img.get_fdata(dtype=np.float32))
    labels = None
    lp = folder / "labels.nii.gz"
    if lp.exists():
        labels = np.asarray(nib.load(str(lp)).dataobj).astype(np.uint8)
    return Volume(image=image, spacing=spacing, labels=labels)
