"""Tessellation, viewer payload, cache, interference and the software renderer."""
import base64
import copy
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pusher.cad import build as B  # noqa: E402
from pusher.cad import render as R  # noqa: E402
from pusher.cad import synth as S  # noqa: E402
from pusher.cad.synth import rect_loop  # noqa: E402


def box_part(name, a0, b0, a1, b1, z0, z1, placement=None, kind="arm"):
    return {"name": name, "kind": kind, "role": "rigid", "placement": placement,
            "features": [{"name": "Box", "op": "add", "type": "extrude", "plane": "XY", "offset": z0, "depth": z1 - z0,
                          "profile": {"outer": rect_loop(a0, b0, a1, b1), "holes": []}}],
            "print": {"up": [0, 0, 1]}, "meta": {}}


def mesh_volume(v, t):
    p = v.astype(float)[t]
    return float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6)


def test_tessellate_is_outward_and_close():
    for spec in (S.synth_arm("Arm_T"), S.synth_cup("Cup_T"), S.synth_puck("Puck_T"), S.synth_hub("Hub_T")):
        shape = B.build_part(spec)
        v, t = B.tessellate(spec)
        assert v.dtype == np.float32 and t.dtype == np.uint32
        assert v.ndim == 2 and v.shape[1] == 3 and t.ndim == 2 and t.shape[1] == 3
        assert len(t) > 10 and t.max() < len(v)
        assert mesh_volume(v, t) == pytest.approx(B.volume_mm3(shape), rel=0.02), spec["name"]     # > 0: outward
        lo, hi = B.bbox(shape)
        assert v.min(axis=0) == pytest.approx(np.array(lo), abs=0.2) and v.max(axis=0) == pytest.approx(np.array(hi), abs=0.2)
        # a finer tolerance gives more triangles and a better volume
        v2, t2 = B.tessellate(spec, 0.02, 0.1)
        assert len(t2) >= len(t)
        assert abs(mesh_volume(v2, t2) - B.volume_mm3(shape)) <= abs(mesh_volume(v, t) - B.volume_mm3(shape)) + 1e-6


def test_mesh_payload_round_trip():
    specs = [S.synth_arm("Arm_P", place=S.placement((1, 2, 3), yaw=30)), S.synth_cup("Cup_P"), S.synth_hub("Hub_P")]
    payload = B.mesh_payload(specs)
    text = json.dumps(payload)                                  # JSON-able as is
    assert [p["name"] for p in payload] == ["Arm_P", "Cup_P", "Hub_P"]
    for spec, item in zip(specs, json.loads(text)):
        assert item["kind"] == spec["kind"] and item["role"] == spec["role"]
        assert item["placement"] == spec["placement"]
        v = np.frombuffer(base64.b64decode(item["vertices_b64"]), dtype="<f4").reshape(-1, 3)
        t = np.frombuffer(base64.b64decode(item["triangles_b64"]), dtype="<u4").reshape(-1, 3)
        assert len(v) == item["n_vertices"] and len(t) == item["n_triangles"]
        v0, t0 = B.tessellate(spec)
        assert np.array_equal(v, v0) and np.array_equal(t, t0)
        # vertices are in LOCAL coordinates (the viewer applies the placement)
        lo, hi = B.bbox(B.build_part(spec))
        assert v.min(axis=0) == pytest.approx(np.array(lo), abs=0.2) and v.max(axis=0) == pytest.approx(np.array(hi), abs=0.2)
    assert len(text) < 1.5e6                                    # three parts: well under a megabyte and a half


def test_cache_hits_and_keys():
    B.clear_cache()
    a = S.synth_cup("Cup_1", place=S.placement((0, 0, 0)))
    b = copy.deepcopy(a)
    b["name"] = "Cup_2"
    b["placement"] = S.placement((50, 0, 0), yaw=90)
    b["meta"] = {"other": 1}
    c = S.synth_cup("Cup_3", r_out=15.5)
    assert B.geometry_key(a) == B.geometry_key(b) != B.geometry_key(c)
    shapes = B.build_all([a, b, c])
    info = B.cache_info()
    assert info["misses"] == 2 and info["hits"] == 1 and info["size"] == 2
    assert shapes["Cup_1"] is shapes["Cup_2"]                   # same geometry: one build
    seen = []
    again = B.build_all([a, b, c], progress=lambda i, n, name: seen.append((i, n, name)))
    assert again["Cup_1"] is shapes["Cup_1"] and again["Cup_3"] is shapes["Cup_3"]
    assert B.cache_info()["misses"] == 2 and B.cache_info()["hits"] == 4
    assert seen == [(1, 3, "Cup_1"), (2, 3, "Cup_2"), (3, 3, "Cup_3")]
    # any geometric change is a miss
    d = copy.deepcopy(a)
    d["features"][0]["depth"] += 0.1
    assert B.geometry_key(d) != B.geometry_key(a)
    B.get_shape(d)
    assert B.cache_info()["misses"] == 3
    assert B.get_report(a)[-1]["feature"] == "<clean>"
    with pytest.raises(ValueError):
        B.build_all([a, a])
    B.clear_cache()
    assert B.cache_info() == {"hits": 0, "misses": 0, "size": 0}


def test_interference_volume_and_location():
    a = box_part("A", 0, 0, 10, 10, 0, 10)
    b = box_part("B", 0, 0, 10, 10, 0, 10, placement={"origin": [7, 8, 9], "x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]})
    wa, wb = B.place(B.build_part(a), a["placement"]), B.place(B.build_part(b), b["placement"])
    det = B.interference_detail(wa, wb)
    assert det["volume"] == pytest.approx(3 * 2 * 1, rel=1e-6) and det["pieces"] == 1
    assert np.array(det["bbox"]) == pytest.approx(np.array([[7, 8, 9], [10, 10, 10]]), abs=1e-6)
    assert det["centre"] == pytest.approx([8.5, 9.0, 9.5], abs=1e-6)
    assert B.interference(wa, wb) == pytest.approx(6.0, rel=1e-6)
    # touching and separate parts do not interfere
    c = B.place(B.build_part(a), {"origin": [10, 0, 0], "x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]})
    d = B.place(B.build_part(a), {"origin": [30, 0, 0], "x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]})
    assert B.interference(wa, c) == pytest.approx(0.0, abs=1e-6) and B.interference(wa, d) == 0.0
    assert B.min_distance(wa, d) == pytest.approx(20.0, abs=1e-6) and B.min_distance(wa, wb) == pytest.approx(0.0, abs=1e-9)
    # rotated part: 45 deg about z through the corner -> the overlap is a triangle prism
    r = np.sqrt(0.5)
    e = B.place(B.build_part(a), {"origin": [5, 5, 2], "x": [r, r, 0], "y": [-r, r, 0], "z": [0, 0, 1]})
    assert B.interference(wa, e) == pytest.approx((25.0 - 0.0) * 8.0 - 0.0, rel=1e-6)      # quarter of A above z = 2


def test_assembly_interference_lists_pairs():
    ident = lambda o: {"origin": list(o), "x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}
    specs = [
        box_part("Arm_A", 0, 0, 10, 10, 0, 10, ident((0, 0, 0)), kind="arm"),
        box_part("Cup_A", 0, 0, 10, 10, 0, 10, ident((9, 0, 0)), kind="cup"),        # 1 x 10 x 10 into Arm_A
        box_part("Arm_B", 0, 0, 10, 10, 0, 10, ident((0, 9.5, 0)), kind="arm"),      # 10 x 0.5 x 10 into Arm_A
        box_part("Cup_B", 0, 0, 1, 1, 0, 1, ident((-0.5, 5, 5)), kind="cup"),        # 0.5 mm3 into Arm_A: below 1
        box_part("Coupon", 0, 0, 10, 10, 0, 10, ident((0, 0, 0)), kind="coupon"),    # ignored by default
    ]
    res = B.assembly_interference(specs)
    pairs = {(r["a"], r["b"]): r for r in res}
    assert set(pairs) == {("Arm_A", "Cup_A"), ("Arm_A", "Arm_B"), ("Cup_A", "Arm_B")}
    assert [r["volume"] for r in res] == sorted((r["volume"] for r in res), reverse=True)
    r1 = pairs[("Arm_A", "Cup_A")]
    assert r1["volume"] == pytest.approx(100.0, rel=1e-6) and r1["category"] == "cup-own-arm"
    assert np.array(r1["bbox"]) == pytest.approx(np.array([[9, 0, 0], [10, 10, 10]]), abs=1e-6)
    assert r1["centre_in_b"] == pytest.approx([0.5, 5, 5], abs=1e-6)                 # in Cup_A's own frame
    assert pairs[("Arm_A", "Arm_B")]["category"] == "arm-arm"
    assert pairs[("Arm_A", "Arm_B")]["volume"] == pytest.approx(50.0, rel=1e-6)
    assert pairs[("Cup_A", "Arm_B")]["category"] == "cup-other-arm"
    small = B.assembly_interference(specs, min_volume=0.1)
    assert ("Arm_A", "Cup_B") in {(r["a"], r["b"]) for r in small}


def test_render_views_writes_png(tmp_path):
    ident = lambda o: {"origin": list(o), "x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}
    specs = [box_part("Arm_A", 0, 0, 30, 10, 0, 5, ident((0, 0, 0)), kind="arm"),
             box_part("Cup_A", 0, 0, 8, 8, 0, 20, ident((40, 0, 0)), kind="cup"),
             S.synth_puck("Puck_A", place=S.placement((20, 30, 0)))]
    out = R.render_views(specs, str(tmp_path / "v.png"), views=("top", "front", "right", "iso"), size=160)
    import matplotlib.image as mpimg

    img = mpimg.imread(out)
    assert img.shape[0] > 200 and img.shape[1] > 200
    assert (img[..., :3].min(axis=2) < 0.9).mean() > 0.01           # something was drawn
    # the rasteriser: top view of two boxes, the taller one is nearer the camera where they overlap
    meshes = R.world_meshes(specs, parts=["Arm_A", "Cup_A"])
    assert [m["name"] for m in meshes] == ["Arm_A", "Cup_A"]
    image, label, mm_px = R._render_one(meshes, "top", 200, dict(R.KIND_COLORS), None, 1, (1.0, 1.0, 1.0))
    assert label == "top" and image.shape[1] == 200
    # screen right = +X, up = +Y: the arm (orange) is left of the cup (blue)
    ys, xs = np.nonzero(image[..., 2] > image[..., 0] + 0.2)        # bluish pixels
    yo, xo = np.nonzero(image[..., 0] > image[..., 2] + 0.2)        # orange pixels
    assert len(xs) > 20 and len(xo) > 20 and xs.mean() > xo.mean()
    close = R.render_views(specs, str(tmp_path / "c.png"), views=((0.0, -1.0, -0.3),), parts=["Cup_A"],
                           focus=((44, 4, 10), 15.0), size=120)
    assert os.path.getsize(close) > 1000
    with pytest.raises(ValueError):
        R.render_views(specs, str(tmp_path / "x.png"), views=("sideways",))
