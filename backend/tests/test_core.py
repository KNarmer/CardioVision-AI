"""Unit tests for geometry, defects, measurements, physics and growth."""
import numpy as np
import pytest

from app.services.defects import derive_vsd
from app.services.growth import bsa_haycock, linear_scale, project_growth
from app.services.hemodynamics.physics import Geometry, Physiology, solve
from app.services.measurements import vessel_profile
from app.services.mesh_generator import mask_to_mesh, patch_geometry, patch_mesh
from app.services.phantom import PhantomParams, generate_phantom


@pytest.fixture(scope="module")
def phantoms():
    return {v: generate_phantom(PhantomParams.preset(v)) for v in ("normal", "vsd", "tof")}


def test_phantom_labels_cover_all_structures(phantoms):
    for vol in phantoms.values():
        present = set(np.unique(vol.labels)) - {0}
        assert present == set(range(1, 9))


def test_vsd_detected_only_when_present(phantoms):
    assert not derive_vsd(phantoms["normal"])["present"]
    vsd = derive_vsd(phantoms["vsd"])
    assert vsd["present"]
    assert 5.0 < vsd["equivalent_diameter_mm"] < 11.0  # designed as 7 mm


def test_pulmonary_stenosis_detected_in_tof(phantoms):
    normal = vessel_profile(phantoms["normal"], "PA")
    tof = vessel_profile(phantoms["tof"], "PA")
    assert tof["stenosis_ratio"] < normal["stenosis_ratio"]
    assert tof["min_radius_mm"] < 0.6 * normal["min_radius_mm"]


def test_physics_regimes():
    ph = Physiology(age_years=1.0)
    normal = solve(Geometry(0.0, 5.0, 5.0), ph)
    assert normal["qp_qs"] == pytest.approx(1.0) and normal["shunt_direction"] == "none"

    vsd = solve(Geometry(40.0, 5.0, 5.0), ph)
    assert vsd["shunt_direction"] == "left-to-right" and vsd["qp_qs"] > 1.5

    tof = solve(Geometry(60.0, 2.0, 4.5), ph)
    assert tof["rv_lv_pressure_ratio"] >= 0.95  # pressures equalise across a large VSD
    assert tof["rvot_peak_gradient_mmhg"] > 30


def test_mesh_and_patch(phantoms):
    vol = phantoms["normal"]
    mesh = mask_to_mesh(vol.labels == 1, vol)
    assert mesh is not None and len(mesh.faces) > 100
    loop = [[np.cos(a) * 5, np.sin(a) * 5, 0.0] for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)]
    g = patch_geometry(loop)
    assert g["area_mm2"] == pytest.approx(np.pi * 25, rel=0.06)
    assert patch_mesh(loop).volume > 0


def test_growth_model():
    assert bsa_haycock(9.6, 75) == pytest.approx(0.45, abs=0.03)
    assert linear_scale(1, 10) > 1.4
    g = project_growth(1.0, 10.0, native_diameters_mm={"PA": 8.0}, fixed_conduit_diameter_mm=12.0)
    assert g["projected_native_diameters_mm"]["PA"] > 11
    assert g["conduit_peak_gradient_mmhg"]["target"] > g["conduit_peak_gradient_mmhg"]["now"]
