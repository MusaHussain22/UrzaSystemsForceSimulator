"""Core design checks: the default design builds, forces are sane, and the geometry rules hold."""
import math
import numpy as np
import pytest
from pusher import config as C
from pusher.design import get_designer


@pytest.fixture(scope="module")
def D():
    return get_designer()


@pytest.fixture(scope="module")
def design(D):
    return D.build(C.default_config())


def test_all_sites_built(design):
    assert set(design["sites"]) == set(C.SITE_ORDER)
    assert not [w for w in design["warnings"] if w["level"] == "error"]
    names = [p["name"] for p in design["parts"]]
    assert names[0] == "Hub" and "Coupon" in names and "Puck_GND_L" in names
    assert len(names) == len(set(names))


def test_default_forces_near_target(design):
    tgt = design["config"]["global"]["f_target"]
    for n, s in design["sites"].items():
        assert 0.6 * tgt < s["force"] < 1.6 * tgt, (n, s["force"])
        assert s["strain"] < s["strain_limit"], n
        assert s["k0"] > 0


def test_more_depth_means_more_force(D):
    cfg = C.default_config()
    last = {n: -1.0 for n in C.SITE_ORDER}
    for click in range(0, cfg["global"]["click_range"] + 1):
        for n in C.SITE_ORDER:
            cfg["sites"][n]["click"] = click
        d = D.build(cfg, with_parts=False)
        for n, s in d["sites"].items():
            assert s["force"] > last[n], (n, click)
            last[n] = s["force"]


def test_no_contact_no_force(D):
    cfg = C.default_config()
    for n in C.SITE_ORDER:
        cfg["sites"][n]["depth_base"] = 5.0
        cfg["sites"][n]["gap"] = 14.0
    d = D.build(cfg, with_parts=False)
    assert all(s["force"] == 0 and s["deflection"] == 0 for s in d["sites"].values())


def test_stiffer_filament_and_print_direction(D):
    cfg = C.default_config()
    base = D.build(cfg, with_parts=False)["sites"]["GND"]["force"]
    cfg["global"]["lines"] = "stacked"
    weak = D.build(cfg, with_parts=False)["sites"]["GND"]["force"]
    assert weak < base                      # layers stacked along the arm are softer than lines along it
    cfg = C.default_config()
    cfg["sites"]["GND"]["filament"] = "tpu_95a"
    soft = D.build(cfg, with_parts=False)["sites"]["GND"]["force"]
    assert soft < 0.1 * base


def test_calibration_scales_force(D):
    cfg = C.default_config()
    f0 = D.build(cfg, with_parts=False)["sites"]["O1"]["force"]
    cfg["calibration"] = {"petg": 1.5}
    f1 = D.build(cfg, with_parts=False)["sites"]["O1"]["force"]
    assert f1 == pytest.approx(1.5 * f0, rel=0.03)


def test_left_right_pairs_are_balanced(design):
    s = design["sites"]
    assert abs(s["O1"]["force"] - s["O2"]["force"]) < 0.25
    assert abs(s["GND"]["force"] - s["GND_L"]["force"]) < 0.25


def test_bows_stay_level(design):
    for n in ("Cz", "REF", "Pz"):
        assert abs(design["sites"][n]["tip_tilt_deg"]) < 3.0, n


def test_clearances(design):
    g = design["config"]["global"]
    for n, s in design["sites"].items():
        assert s["shell_clear_worn"] > g["post_h"], n          # wire posts clear the shell
        assert s["hub_clear"] > 0.3, n
        assert s["blade_clear_worn"] > 0.3, n


def test_screws_do_not_point_at_the_head(design):
    """Foot screws go in along -n (toward the shell); the pin screws run along the arm width (sideways)."""
    for p in design["parts"]:
        if p["kind"] != "arm":
            continue
        assert any(f["name"].startswith("FootScrewHole") and f["type"] == "revolve" for f in p["features"])
        assert any(f["name"] == "PinHole" and f["plane"] == "XY" for f in p["features"])


def test_hard_stop_respects_force_limit(D):
    cfg = C.default_config()
    cfg["global"]["f_max"] = 2.0
    d = D.build(cfg)
    for n, s in d["sites"].items():
        c = s["hard_stop_click"]
        cfg2 = C.default_config()
        cfg2["sites"][n]["click"] = c
        f = D.build(cfg2, with_parts=False)["sites"][n]["force"]
        assert f <= 2.0 + 1e-6 or c == 0
        cup = next(p for p in d["parts"] if p["name"] == f"Cup_{n}")
        assert cup["meta"]["slot_range"] == c


def test_autosize_hits_target(D):
    cfg = C.default_config()
    for n in C.SITE_ORDER:
        cfg["sites"][n]["t"] = 3.5
    cfg = D.autosize(cfg)
    d = D.build(cfg, with_parts=False)
    tgt = cfg["global"]["f_target"]
    for n, s in d["sites"].items():
        assert abs(s["force"] - tgt) < 0.25 * tgt, (n, s["force"])


def test_partspec_schema(design):
    for p in design["parts"]:
        pl = p["placement"]
        R = np.array([pl["x"], pl["y"], pl["z"]])
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-4), p["name"]
        assert np.linalg.det(R) == pytest.approx(1.0, abs=1e-4), p["name"]
        if p["kind"] == "hub":
            hb = p["hub"]
            assert len(hb["top_z"]) == len(hb["grid_y"]) and len(hb["top_z"][0]) == len(hb["grid_x"])
            assert len(hb["seats"]) == 5 + 3 * 2
            continue
        for f in p["features"]:
            assert f["op"] in ("add", "cut") and f["plane"] in ("XY", "XZ", "YZ")
            if f.get("type", "extrude") == "extrude":
                assert f["depth"] > 0
            else:
                assert len(f["axis"]) == 2
