"""End-to-end API tests against a phantom Tetralogy case."""
import numpy as np

from conftest import disc_around


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_demo_case_has_meshes_and_analysis(tof_case):
    keys = {m["key"] for m in tof_case["meshes"]}
    assert {"LV", "RV", "AO", "PA", "VSD", "CONDUCTION_ZONE"} <= keys
    assert tof_case["vsd"]["present"]
    assert tof_case["measurements"]["vessels"]["PA"]["stenosis_ratio"] < 0.7


def test_mesh_and_slice_endpoints(client, tof_case):
    cid = tof_case["meta"]["id"]
    r = client.get(f"/api/cases/{cid}/meshes/LV.glb")
    assert r.status_code == 200 and r.content[:4] == b"glTF"
    r = client.get(f"/api/cases/{cid}/slice/axial/40.png")
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    geo = client.get(f"/api/cases/{cid}/slice/axial/40").json()
    assert len(geo["corners_mm"]) == 4


def test_vsd_patch_closes_shunt(client, tof_case):
    cid = tof_case["meta"]["id"]
    vsd = tof_case["vsd"]
    patch = disc_around(vsd["center_mm"], vsd["normal_lv_to_rv"], vsd["equivalent_diameter_mm"] / 2 + 3)
    r = client.post(f"/api/cases/{cid}/hemodynamics", json={"patches": [patch]})
    body = r.json()
    assert r.status_code == 200 and body["available"]
    assert body["patches"][0]["type"] == "vsd_closure"
    assert body["vsd_covered_fraction"] > 0.9
    assert body["repaired"]["shunt_direction"] == "none"
    # Closing the VSD with RVOT obstruction left in place: RV pressure stays high.
    assert body["repaired"]["rv_systolic_mmhg"] > 50


def test_full_tof_repair_lowers_rv_pressure(client, tof_case):
    cid = tof_case["meta"]["id"]
    vsd = tof_case["vsd"]
    pa = tof_case["measurements"]["vessels"]["PA"]
    vsd_patch = disc_around(vsd["center_mm"], vsd["normal_lv_to_rv"], vsd["equivalent_diameter_mm"] / 2 + 3)
    pts = np.asarray(pa["points_mm"])
    i = pa["min_radius_index"]
    axis = pts[min(i + 2, len(pts) - 1)] - pts[max(i - 2, 0)]
    # A strip lying on the anterior wall of the throat, elongated along the vessel.
    throat = np.asarray(pa["min_radius_location_mm"])
    side = np.cross(axis, [1.0, 0, 0])
    side /= np.linalg.norm(side)
    axis /= np.linalg.norm(axis)
    rvot_patch = [(throat + side * pa["min_radius_mm"] + axis * a * 6 + np.cross(axis, side) * b * 3).tolist()
                  for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    body = client.post(f"/api/cases/{cid}/hemodynamics",
                       json={"patches": [vsd_patch, rvot_patch]}).json()
    types = {p["type"] for p in body["patches"]}
    assert types == {"vsd_closure", "rvot_patch"}
    assert body["repaired"]["rv_systolic_mmhg"] < body["baseline"]["rv_systolic_mmhg"] - 20
    assert body["repaired"]["rvot_peak_gradient_mmhg"] < body["baseline"]["rvot_peak_gradient_mmhg"]


def test_patch_check_and_growth(client, tof_case):
    cid = tof_case["meta"]["id"]
    vsd = tof_case["vsd"]
    patch = disc_around(vsd["center_mm"], vsd["normal_lv_to_rv"], vsd["equivalent_diameter_mm"] / 2 + 1)
    chk = client.post(f"/api/cases/{cid}/patch/check", json={"points": patch}).json()
    assert chk["conduction"]["checked"]
    assert chk["conduction"]["warning"]  # a patch hugging the rim passes near the zone
    g = client.post(f"/api/cases/{cid}/growth", json={"target_age_years": 8.0,
                                                       "fixed_conduit_diameter_mm": 12}).json()
    assert g["native_linear_scale"] > 1.3


def test_risk_is_honestly_unavailable(client, tof_case):
    cid = tof_case["meta"]["id"]
    assert client.get("/api/risk/status").json()["available"] is False
    assert client.post(f"/api/cases/{cid}/risk", json={"diagnosis": "tof"}).json()["available"] is False


def test_export_formats(client, tof_case):
    cid = tof_case["meta"]["id"]
    vsd = tof_case["vsd"]
    patch = disc_around(vsd["center_mm"], vsd["normal_lv_to_rv"], 6)
    for fmt in ("stl", "glb", "obj"):
        r = client.post(f"/api/cases/{cid}/export", json={"format": fmt, "patches": [patch]})
        assert r.status_code == 200 and len(r.content) > 1000, fmt


def test_conference_room_relays_messages(client, tof_case):
    cid = tof_case["meta"]["id"]
    with client.websocket_connect(f"/ws/rooms/r1?case_id={cid}") as a:
        assert a.receive_json()["type"] == "state"
        a.receive_json()  # presence
        with client.websocket_connect(f"/ws/rooms/r1?case_id={cid}") as b:
            assert b.receive_json()["type"] == "state"
            b.receive_json()
            a.receive_json()  # presence update for a
            a.send_json({"type": "annotation", "id": "n1", "point": [0, 0, 0], "text": "avoid here"})
            msg = b.receive_json()
            assert msg["type"] == "annotation" and msg["text"] == "avoid here"


def test_segmentation_without_weights_explains(client, tof_case):
    cid = tof_case["meta"]["id"]
    r = client.post(f"/api/cases/{cid}/segment")
    assert r.status_code == 409
    assert "weights" in r.json()["detail"] or "MONAI" in r.json()["detail"]
