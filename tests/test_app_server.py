"""HTTP tests for the local web app (pusher/server.py): every endpoint, JSON shapes, bad input, export."""
import base64
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request
import zipfile

import pytest

from pusher import config as C
from pusher.server import create_server

WEB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pusher", "web")


class Client:
    def __init__(self, port):
        self.base = f"http://127.0.0.1:{port}"

    def call(self, path, body=None, raw=None, method=None, ctype="application/json", parse=True):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        headers = {"Content-Type": ctype} if data is not None and ctype else {}
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=120) as f:
                status, payload, hdr = f.status, f.read(), f.headers
        except urllib.error.HTTPError as e:
            status, payload, hdr = e.code, e.read(), e.headers
        if parse:
            payload = json.loads(payload.decode("utf-8"))
        return status, payload, hdr

    def wait(self, job_id, timeout=300, tick=None):
        t0 = time.time()
        while True:
            status, j, _ = self.call("/api/job/" + job_id)
            assert status == 200
            if j["status"] != "running":
                return j
            assert time.time() - t0 < timeout, f"job still running after {timeout} s: {j}"
            if tick:
                tick()
            time.sleep(0.25)


@pytest.fixture(scope="module")
def srv(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("app")
    httpd, app = create_server(0, config_path=str(tmp / "user_config.json"), exports_dir=str(tmp / "exports"))
    t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    c = Client(httpd.server_address[1])
    c.app, c.tmp = app, tmp
    yield c
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(scope="module")
def boot(srv):
    status, b, _ = srv.call("/api/bootstrap")
    assert status == 200
    return b


def assert_error(result, status):
    code, body, hdr = result
    assert code == status, body
    assert hdr.get_content_type() == "application/json"
    assert isinstance(body.get("error"), str) and body["error"]


# ---- static files ----------------------------------------------------------------------------------------
def test_page_and_vendored_three(srv):
    status, html, hdr = srv.call("/", parse=False)
    assert status == 200 and hdr.get_content_type() == "text/html"
    assert b"Helmet Pusher" in html and b'src="app.js"' in html
    for path, kind in [("/app.js", "text/javascript"), ("/viewer.js", "text/javascript"), ("/style.css", "text/css"),
                       ("/vendor/three.module.js", "text/javascript"), ("/vendor/three.core.js", "text/javascript"),
                       ("/vendor/OrbitControls.js", "text/javascript")]:
        status, body, hdr = srv.call(path, parse=False)
        assert status == 200 and hdr.get_content_type() == kind and len(body) > 500, path
    status, body, _ = srv.call("/vendor/OrbitControls.js", parse=False)
    assert b"from './three.module.js'" in body and b"from 'three'" not in body


def test_page_has_no_network_dependencies():
    # the app must work offline: nothing in our own files may be fetched from another host
    for name in ("index.html", "app.js", "viewer.js", "style.css"):
        text = open(os.path.join(WEB, name), encoding="utf8").read()
        for marker in ("https://", "//cdn", "unpkg", "jsdelivr", "googleapis"):
            assert marker not in text, f"{name} refers to {marker}"
        rest = text.replace("http://www.w3.org/2000/svg", "")
        assert "http://" not in rest, name


def test_static_missing_and_traversal(srv):
    assert_error(srv.call("/nope.js"), 404)
    assert_error(srv.call("/..%2f..%2fpusher/server.py"), 404)
    assert_error(srv.call("/download/..%2f..%2fuser_config.json"), 404)


# ---- bootstrap / context ---------------------------------------------------------------------------------
def test_bootstrap_shape(boot):
    assert boot["site_order"] == list(C.SITE_ORDER)
    assert set(boot["config"]["sites"]) == set(C.SITE_ORDER)
    assert boot["defaults"]["global"]["f_target"] > 0
    fil = boot["filaments"]
    assert len([f for f in fil if not f["custom"]]) == 5
    for f in fil:
        assert {"key", "name", "E_xy", "E_z", "max_strain_design", "use", "E_eff", "calibration"} <= set(f)
        assert f["use"], "each built-in filament says what it is good for"
    names = {m["name"] for m in boot["context"]}
    assert {"shell", "head"} <= names and any(n.startswith("electrode_local/") for n in names)
    assert "solidworks" not in boot
    d = boot["design"]
    assert "error" not in d and set(d["sites"]) <= set(C.SITE_ORDER) and len(d["sites"]) >= 7


def test_context_bin_matches_manifest(srv, boot):
    status, blob, hdr = srv.call("/api/context.bin", parse=False)
    assert status == 200 and hdr.get_content_type() == "application/octet-stream"
    need = max(max(m["v_off"] + 12 * m["v_count"], m["t_off"] + 12 * m["t_count"]) for m in boot["context"])
    assert len(blob) >= need
    assert all(m["v_off"] % 4 == 0 and m["t_off"] % 4 == 0 for m in boot["context"])


# ---- design ----------------------------------------------------------------------------------------------
def test_design_shape_and_live_force(srv, boot):
    cfg = json.loads(json.dumps(boot["config"]))
    status, d, _ = srv.call("/api/design", {"config": cfg, "client": "t", "seq": 1})
    assert status == 200 and d["seq"] == 1 and d["ms"] >= 0
    for key in ("config", "sites", "view", "warnings", "hub", "filaments"):
        assert key in d
    assert "parts" not in d
    for n, s in d["sites"].items():
        for k in ("cyton", "arm", "filament", "t", "depth_base", "depth_min", "click", "gap", "deflection", "force", "k0",
                  "strain", "strain_limit", "hard_stop_click", "pressure_kpa", "curve"):
            assert k in s, (n, k)
        assert len(s["curve"]["delta"]) == len(s["curve"]["force"]) > 5
        v = d["view"][n]
        assert len(v["free"]) == len(v["worn"]) == len(v["thickness"]) and len(v["normal"]) == 3
        for pl in ("cup_free", "cup_worn", "electrode_free", "electrode_worn"):
            assert set(v[pl]) >= {"origin", "x", "y", "z"}
    assert len(d["hub"]["outline_world"]) > 3
    for w in d["warnings"]:
        assert {"site", "level", "msg"} <= set(w)
    # more push -> more force
    f0 = d["sites"]["O1"]["force"]
    cfg["sites"]["O1"]["design_defl"] = cfg["sites"]["O1"]["design_defl"] + 3
    status, d2, _ = srv.call("/api/design", {"config": cfg, "client": "t", "seq": 2})
    assert status == 200 and d2["sites"]["O1"]["force"] > f0
    assert d2["sites"]["O1"]["deflection"] > d["sites"]["O1"]["deflection"]
    # a request older than one already seen from the same page is dropped, not computed
    status, d3, _ = srv.call("/api/design", {"config": cfg, "client": "t", "seq": 1})
    assert status == 200 and d3.get("stale") is True


def test_design_defaults_when_config_missing(srv):
    status, d, _ = srv.call("/api/design", {})
    assert status == 200 and len(d["sites"]) >= 7


def test_design_with_parts_gives_print_notes(srv, boot):
    status, d, _ = srv.call("/api/design", {"config": boot["config"], "with_parts": True})
    assert status == 200
    kinds = {p["kind"] for p in d["parts"]}
    assert {"hub", "arm", "cup"} <= kinds
    for p in d["parts"]:
        assert p["name"] and isinstance(p["notes"], str) and p["filament_name"]
    assert any(p["notes"] for p in d["parts"])


def test_custom_filament_and_calibration_change_the_force(srv, boot):
    cfg = json.loads(json.dumps(boot["config"]))
    _, base, _ = srv.call("/api/design", {"config": cfg})
    cfg["custom_filaments"] = [{"key": "custom_soft", "name": "Soft test", "E_xy": 400.0, "E_z": 340.0, "max_strain_design": 0.03}]
    cfg["sites"]["O1"]["filament"] = "custom_soft"
    _, d, _ = srv.call("/api/design", {"config": cfg})
    assert d["sites"]["O1"]["filament"] == "custom_soft"
    assert d["sites"]["O1"]["force"] < base["sites"]["O1"]["force"]
    assert any(f["key"] == "custom_soft" and f["custom"] for f in d["filaments"])
    cfg["calibration"] = {"custom_soft": 2.0}
    _, d2, _ = srv.call("/api/design", {"config": cfg})
    assert d2["sites"]["O1"]["force"] > d["sites"]["O1"]["force"]
    row = next(f for f in d2["filaments"] if f["key"] == "custom_soft")
    assert row["calibrated"] and row["E_eff"] == pytest.approx(2.0 * row["E_nominal"])


# ---- bad input -------------------------------------------------------------------------------------------
def test_bad_requests_return_json_errors(srv):
    assert_error(srv.call("/api/design", raw=b"{not json"), 400)
    assert_error(srv.call("/api/design", raw=b"[1, 2]"), 400)
    assert_error(srv.call("/api/design", {"config": "nope"}), 400)
    assert_error(srv.call("/api/design", {"config": {"global": 5}}), 400)
    assert_error(srv.call("/api/design", raw=b"{}", ctype="text/plain"), 415)
    assert_error(srv.call("/api/nothing", {}), 404)
    assert_error(srv.call("/api/nothing"), 404)
    assert_error(srv.call("/api/job/doesnotexist"), 404)
    assert_error(srv.call("/api/autosize", {"sites": ["Nope"]}), 400)
    assert_error(srv.call("/api/autosize", {"sites": "Fz"}), 400)
    assert_error(srv.call("/api/export", {"format": "sldprt"}), 400)
    assert_error(srv.call("/api/export", {"also_stl": "yes"}), 400)
    assert_error(srv.call("/api/config", {"config": 3}), 400)
    assert_error(srv.call("/api/config", {}), 400)
    assert_error(srv.call("/api/design", {}, method="PUT"), 405)
    # garbage values inside a config are clamped or replaced, never a crash
    status, d, _ = srv.call("/api/design", {"config": {"global": {"f_target": "abc", "click_range": 999}, "sites": {"Fz": {"t": None, "gap": "x"}}}})
    assert status == 200 and d["config"]["global"]["click_range"] <= 16
    # and the server is still alive
    status, health, _ = srv.call("/api/health")
    assert status == 200 and health["ok"] is True


# ---- calibrate -------------------------------------------------------------------------------------------
def test_calibrate(srv, boot):
    body = {"filament": "petg", "mass_g": 100, "deflection_mm": 5.0, "free_length_mm": 70, "t": 2.5, "b": 12}
    status, r, _ = srv.call("/api/calibrate", body)
    assert status == 200
    assert r["E"] > 0 and r["E_small_deflection"] > 0 and r["force_N"] == pytest.approx(0.9807, abs=1e-3)
    assert r["factor"] == pytest.approx(r["E"] / r["E_nominal"], rel=1e-3)
    assert r["E_corrected"] == pytest.approx(r["E"], rel=1e-3)
    # a stiffer reading (smaller drop) gives a larger modulus
    status, r2, _ = srv.call("/api/calibrate", dict(body, deflection_mm=2.5))
    assert status == 200 and r2["E"] > r["E"]
    # feeding the factor back makes the design use the measured modulus
    cfg = json.loads(json.dumps(boot["config"]))
    cfg["calibration"] = {"petg": r["factor"]}
    _, d, _ = srv.call("/api/design", {"config": cfg})
    row = next(f for f in d["filaments"] if f["key"] == "petg")
    assert row["E_eff"] == pytest.approx(r["E"], rel=2e-3)
    for bad in ({"mass_g": 0}, {"deflection_mm": -1}, {"t": "thick"}, {"filament": "unobtainium"}, {"deflection_mm": 500}, {"mass_g": None}):
        assert_error(srv.call("/api/calibrate", dict(body, **bad)), 400)


# ---- config ----------------------------------------------------------------------------------------------
def test_config_save_load_reset(srv, boot):
    path = srv.tmp / "user_config.json"
    cfg = json.loads(json.dumps(boot["config"]))
    cfg["sites"]["Cz"]["gap"] = 11.5
    cfg["global"]["f_target"] = 1.8
    cfg["autosize_notes"] = [{"site": "Cz", "msg": "x"}]
    status, r, _ = srv.call("/api/config", {"config": cfg})
    assert status == 200 and r["saved"] is True and r["path"] == str(path)
    on_disk = json.loads(path.read_text(encoding="utf8"))
    assert on_disk["sites"]["Cz"]["gap"] == 11.5 and "autosize_notes" not in on_disk
    status, g, _ = srv.call("/api/config")
    assert status == 200 and g["saved"] is True and g["config"]["sites"]["Cz"]["gap"] == 11.5
    status, b, _ = srv.call("/api/bootstrap")                 # a restart would start from the saved file
    assert b["saved"] is True and b["config"]["global"]["f_target"] == 1.8
    status, r, _ = srv.call("/api/config", {"reset": True})
    assert status == 200 and r["saved"] is False and not path.exists()
    assert r["config"]["sites"]["Cz"]["gap"] == C.default_config()["sites"]["Cz"]["gap"]


# ---- autosize --------------------------------------------------------------------------------------------
def test_autosize_one_site(srv, boot):
    cfg = json.loads(json.dumps(C.default_config()))
    cfg["sites"]["O1"]["t"] = 6.0                               # far too stiff on purpose
    status, r, _ = srv.call("/api/autosize", {"config": cfg, "sites": ["O1"]})
    assert status == 200 and r["job"]
    j = srv.wait(r["job"], timeout=120)
    assert j["status"] == "done", j
    res = j["result"]
    assert set(res) >= {"config", "notes", "changed"} and "autosize_notes" not in res["config"]
    assert "O1" in res["changed"] and res["config"]["sites"]["O1"]["t"] < 6.0
    for n in C.SITE_ORDER:
        if n != "O1":
            assert res["config"]["sites"][n] == cfg["sites"][n], n
        assert res["config"]["sites"][n]["enabled"] == cfg["sites"][n]["enabled"]
    _, d, _ = srv.call("/api/design", {"config": res["config"]})
    target = cfg["global"]["f_target"]
    assert abs(d["sites"]["O1"]["force"] - target) < 0.35 * target or res["notes"]


# ---- CAD: export and exact meshes --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def cad_ok():
    pytest.importorskip("cadquery")
    try:
        import pusher.cad.build  # noqa: F401
    except Exception as e:                      # the CAD module belongs to another work package
        pytest.skip(f"pusher.cad.build does not import: {e}")


def test_export_step_and_stl(srv, boot, cad_ok):
    cfg = json.loads(json.dumps(C.default_config()))
    status, r, _ = srv.call("/api/export", {"config": cfg, "also_stl": True})
    assert status == 200 and r["job"]
    slow = []

    def design_while_exporting():
        t0 = time.time()
        code, d, _ = srv.call("/api/design", {"config": cfg})
        assert code == 200 and d["sites"]
        slow.append(time.time() - t0)
    j = srv.wait(r["job"], timeout=420, tick=design_while_exporting)
    assert j["status"] == "done", j
    res = j["result"]
    assert slow and max(slow) < 5.0, f"design endpoint was blocked by the export: {max(slow):.1f} s"
    out_dir = res["out_dir"]
    assert os.path.dirname(out_dir) == str(srv.tmp / "exports") and os.path.isdir(out_dir)
    paths = {f["path"] for f in res["files"]}
    assert {"HelmetPusher.step", "config.json", "summary.txt"} <= paths
    built = len(d_parts(srv, cfg)) - len(res["failed_parts"])
    assert len([p for p in paths if p.startswith("parts/") and p.endswith(".step")]) == built
    assert len([p for p in paths if p.startswith("stl/") and p.endswith(".stl")]) == built
    for f in res["files"]:
        assert f["size"] > 0 and os.path.isfile(os.path.join(out_dir, f["path"]))
    head = open(os.path.join(out_dir, "HelmetPusher.step"), "rb").read(200)
    assert head.startswith(b"ISO-10303-21")
    summary = open(os.path.join(out_dir, "summary.txt"), encoding="utf8").read()
    for word in ("Print notes", "O1", "force", "stop", "Filament"):
        assert word in summary, word
    assert json.load(open(os.path.join(out_dir, "config.json"), encoding="utf8"))["sites"]["Fz"]["gap"] == cfg["sites"]["Fz"]["gap"]
    status, blob, hdr = srv.call(res["download"], parse=False)
    assert status == 200 and hdr.get_content_type() == "application/zip" and "attachment" in hdr["Content-Disposition"]
    names = set(zipfile.ZipFile(io.BytesIO(blob)).namelist())
    assert paths <= names
    status, one, _ = srv.call(next(f["url"] for f in res["files"] if f["path"] == "summary.txt"), parse=False)
    assert status == 200 and one.decode("utf8") == summary


def d_parts(srv, cfg):
    _, d, _ = srv.call("/api/design", {"config": cfg, "with_parts": True})
    return d["parts"]


def test_export_without_stl(srv, cad_ok):
    status, r, _ = srv.call("/api/export", {"config": C.default_config(), "also_stl": False})
    j = srv.wait(r["job"], timeout=420)
    assert j["status"] == "done", j
    paths = {f["path"] for f in j["result"]["files"]}
    assert "HelmetPusher.step" in paths and not any(p.startswith("stl/") for p in paths)


def test_exact_meshes(srv, cad_ok):
    status, r, _ = srv.call("/api/meshes", {"config": C.default_config()})
    assert status == 200
    j = srv.wait(r["job"], timeout=420)
    assert j["status"] == "done", j
    res = j["result"]
    assert isinstance(res["errors"], list) and len(res["meshes"]) >= 10
    for m in res["meshes"]:
        assert {"name", "kind", "placement", "n_vertices", "n_triangles", "vertices_b64", "triangles_b64"} <= set(m)
        assert len(base64.b64decode(m["vertices_b64"])) == 12 * m["n_vertices"]
        assert len(base64.b64decode(m["triangles_b64"])) == 12 * m["n_triangles"]
    assert {"hub", "arm", "cup"} <= {m["kind"] for m in res["meshes"]}
