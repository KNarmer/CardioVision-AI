"""Upload paths: NIfTI (+labels) through the API, and DICOM series reading."""
import io
import zipfile

import nibabel as nib
import numpy as np
import pytest

from app.services.phantom import PhantomParams, generate_phantom
from app.services.volume_io import load_dicom_series


def _nifti_bytes(arr, affine):
    img = nib.Nifti1Image(arr, affine)
    return img.to_bytes()


def test_nifti_upload_with_labels(client):
    vol = generate_phantom(PhantomParams.preset("vsd"))
    aff = np.diag([vol.spacing] * 3 + [1.0])
    files = {
        "image": ("scan.nii", _nifti_bytes(vol.image, aff), "application/octet-stream"),
        "labels": ("labels.nii", _nifti_bytes(vol.labels, aff), "application/octet-stream"),
    }
    r = client.post("/api/cases/upload", files=files, data={"name": "upload test", "age_years": "1"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["vsd"]["present"]
    assert {"LV", "RV", "PA"} <= {m["key"] for m in body["meshes"]}


def test_upload_rejects_unknown_type(client):
    r = client.post("/api/cases/upload", files={"image": ("scan.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_dicom_series_roundtrip(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    rng = np.random.default_rng(0)
    data = (rng.random((40, 32, 12)) * 1000).astype(np.uint16)  # cols(x), rows(y), slices
    data[5:10, 6:12, 3:6] = 4000  # a bright block to check orientation
    series = generate_uid()
    files = list(range(data.shape[2]))
    rng.shuffle(files)  # write out of order: the reader must sort by position
    for k in files:
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(str(tmp_path / f"{k}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SeriesInstanceUID = series
        ds.Modality = "MR"
        ds.Rows, ds.Columns = data.shape[1], data.shape[0]
        ds.PixelSpacing = [1.0, 1.0]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [0.0, 0.0, float(k) * 2.0]
        ds.SliceThickness = 2.0
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 0
        ds.PixelData = np.ascontiguousarray(data[:, :, k].T).tobytes()
        ds.save_as(str(tmp_path / f"{k}.dcm"), enforce_file_format=True)

    vol = load_dicom_series(tmp_path, target_spacing=1.0)
    # 40 x 32 mm in-plane, 12 slices x 2 mm = 24 mm through-plane, resampled to 1 mm.
    assert vol.shape[2] == pytest.approx(24, abs=1)
    assert sorted(vol.shape[:2]) == [32, 40]
    assert vol.meta["modality"] == "MR"
    assert vol.image.max() > 3000  # bright block survived


def test_dicom_zip_upload(client, tmp_path):
    vol = generate_phantom(PhantomParams.preset("normal"))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("readme.txt", "not dicom")
    r = client.post("/api/cases/upload", files={"image": ("series.zip", buf.getvalue(), "application/zip")})
    assert r.status_code == 400  # clear error, not a crash
    assert "DICOM" in r.json()["detail"]
