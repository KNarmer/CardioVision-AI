import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Isolate test data before the app's settings are first read.
_TMP = tempfile.mkdtemp(prefix="cardiovision-test-")
os.environ["CARDIOVISION_DATA_DIR"] = str(Path(_TMP) / "data")
os.environ["CARDIOVISION_MODELS_DIR"] = str(Path(_TMP) / "models")
os.environ["CARDIOVISION_CREATE_DEMO_CASES"] = "false"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def tof_case(client):
    r = client.post("/api/cases/demo", json={"variant": "tof", "age_years": 1.0})
    assert r.status_code == 200, r.text
    return r.json()


def disc_around(center, normal, radius, n=16):
    """Closed loop of points on a disc — stands in for clicks on the heart surface."""
    c = np.asarray(center, float)
    nrm = np.asarray(normal, float)
    nrm /= np.linalg.norm(nrm)
    tmp = np.array([1.0, 0, 0]) if abs(nrm[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(nrm, tmp)
    u /= np.linalg.norm(u)
    v = np.cross(nrm, u)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return (c + radius * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)).tolist()
