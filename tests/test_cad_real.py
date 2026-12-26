"""End to end on the real parts from pusher.design.build_design().

Skipped when build_design() cannot be imported / run, or when CAD_SKIP_REAL=1. Geometry of the real parts
changes while the layout is tuned, so these tests assert properties, not numbers."""
import json
import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pusher.cad import build as B  # noqa: E402

VOLUME_RANGE = {"arm": (800, 20000), "cup": (800, 8000), "puck": (2000, 20000), "coupon": (500, 12000),
                "hub": (10000, 150000)}
MAX_SIZE = {"arm": 220, "cup": 60, "puck": 60, "coupon": 250, "hub": 260}


@pytest.fixture(scope="module")
def specs():
    if os.environ.get("CAD_SKIP_REAL") == "1":
        pytest.skip("CAD_SKIP_REAL=1")
    try:
        from pusher.design import build_design

        parts = build_design()["parts"]
    except Exception as exc:  # the design code is edited by someone else: never fail on it here
        pytest.skip(f"build_design() failed: {type(exc).__name__}: {exc}")
    if not parts:
        pytest.skip("build_design() returned no parts")
    return list(parts)


@pytest.fixture(scope="module")
def shapes(specs):
    return B.build_all(specs)


def test_every_part_is_one_valid_solid(specs, shapes):
    assert len(specs) >= 10 and len({s["name"] for s in specs}) == len(specs)
    kinds = {s["kind"] for s in specs}
    assert {"hub", "arm", "cup"} <= kinds
    problems = []
    for spec in specs:
        shape = shapes[spec["name"]]
        vol = B.volume_mm3(shape)
        lo, hi = B.bbox(shape)
        size = float(np.max(np.array(hi) - np.array(lo)))
        v0, v1 = VOLUME_RANGE[spec["kind"]]
        if not B.is_valid(shape):
            problems.append(f"{spec['name']}: invalid")
        if len(B.solids_of(shape)) != 1:
            problems.append(f"{spec['name']}: {len(B.solids_of(shape))} solids")
        if not (v0 < vol < v1):
            problems.append(f"{spec['name']}: volume {vol:.0f}")
        if not (5 < size < MAX_SIZE[spec["kind"]]):
            problems.append(f"{spec['name']}: size {size:.0f}")
    assert problems == []


def test_no_feature_is_a_no_op(specs, shapes):
    """Every feature changed the part (a cut that removes nothing or an add inside the body is a spec bug)."""
    problems = []
    for spec in specs:
        report = B.get_report(spec)
        if spec["kind"] != "hub":
            assert [r["feature"] for r in report[:-1]] == [f["name"] for f in spec["features"]]
            for r in report[:-1]:
                assert r["check_error"] is None or abs(r["check_error"]) < 0.1
        problems += [f"{spec['name']} / {w}" for w in B.report_warnings(report)]
    assert problems == []


def test_hub_surfaces_and_seats(specs, shapes):
    hub = next(s for s in specs if s["kind"] == "hub")
    top, under, info = B.hub_surfaces(hub)
    assert info["top_dev"] <= 0.15 and info["under_dev"] <= 0.15
    assert info["min_gap"] > 1.0
    assert info["under_from"] == ("under_z" if hub["hub"].get("under_z") is not None else "thickness")
    shape = shapes[hub["name"]]
    seats = hub["hub"].get("seats") or []
    rep = [r for r in B.get_report(hub) if r["feature"] == "seats"]
    assert (len(rep) == 1 and len(rep[0]["seats"]) == len(seats)) or not seats
    for seat, sinfo in zip(seats, rep[0]["seats"] if rep else []):
        o, n, u = (np.array(seat[k], float) for k in ("origin", "n", "u"))
        assert sinfo["pocket_depth"] > 0.3, seat["name"]                       # the landing is inside the hub
        assert not shape.isInside(tuple(o + 0.15 * n), 1e-6), seat["name"]     # pocket open toward the head
        if float(seat.get("hole_d", 0) or 0) > 0:
            hc = np.array(sinfo["hole_centre"])
            assert sinfo["hole_from"] == ("hole" if seat.get("hole") is not None else "origin")
            assert not shape.isInside(tuple(hc - 0.6 * n), 1e-6), seat["name"]  # the screw hole
            assert sinfo["hole_length"] > 2.5
            side = hc - 0.6 * n + (0.5 * seat["hole_d"] + 0.8) * u
            assert shape.isInside(tuple(side), 1e-6), seat["name"]             # material beside the hole


def test_arm_and_cup_features_present(specs, shapes):
    for spec in specs:
        shape = shapes[spec["name"]]
        feats = {f["name"]: f for f in spec.get("features") or []}
        if spec["kind"] == "arm":
            pin = feats.get("PinHole")
            if pin is not None and "circle" in pin["profile"]["outer"]:
                c = pin["profile"]["outer"]["circle"]["c"]
                assert not shape.isInside((c[0], c[1], 0.0), 1e-6), spec["name"]
            for name, f in feats.items():
                if f.get("type") == "revolve" and f["op"] == "cut":
                    a1, a2 = np.array(f["axis"][0], float), np.array(f["axis"][1], float)
                    pts = [np.array(f["profile"]["outer"]["start"], float)] + [
                        np.array(sg["to"], float) for sg in f["profile"]["outer"]["segs"] if "to" in sg]
                    d = (a2 - a1) / np.linalg.norm(a2 - a1)
                    ts = [float((p - a1) @ d) for p in pts]
                    mid = a1 + 0.5 * (min(ts) + max(ts)) * d
                    assert not shape.isInside((mid[0], mid[1], 0.0), 1e-6), (spec["name"], name)
            lo, hi = B.bbox(shape)
            assert hi[2] - lo[2] >= 11.9                                           # extruded across the width
        if spec["kind"] == "cup":
            lo, hi = B.bbox(shape)
            assert hi[2] > 1.0 and lo[2] < -5.0                                    # wall above, blades below the floor
            assert not shape.isInside((0.0, 0.0, 2.0), 1e-6)                       # cartridge cavity
            for name in ("BladeA", "BladeB"):
                if name in feats and feats[name]["profile"].get("holes"):
                    f = feats[name]
                    hole = f["profile"]["holes"][0]
                    pts = np.array([hole["start"]] + [sg["to"] for sg in hole["segs"]], float)
                    c = pts.mean(axis=0)
                    y = f["offset"] + 0.5 * f["depth"]
                    assert not shape.isInside((c[0], y, c[1]), 1e-6), (spec["name"], name)      # screw slot
                    assert shape.isInside((pts[:, 0].max() + 1.0, y, c[1]), 1e-6), (spec["name"], name)


def test_exports_round_trip(specs, shapes, tmp_path):
    import cadquery as cq

    path = B.export_step_assembly(specs, str(tmp_path / "assembly.step"))
    text = open(path, errors="replace").read()
    products = re.findall(r"PRODUCT\('([^']*)'", text)
    assert [s["name"] for s in specs if s["name"] not in products] == []
    solids = cq.importers.importStep(path).solids().vals()
    assert len(solids) == len(specs)
    assert all(x.isValid() for x in solids)
    total = sum(B.volume_mm3(shapes[s["name"]]) for s in specs)
    assert sum(B.volume_mm3(x) for x in solids) == pytest.approx(total, rel=1e-4)
    world = [np.array(B.bbox(B.place(shapes[s["name"]], s["placement"]))) for s in specs]
    lo, hi = np.min([w[0] for w in world], axis=0), np.max([w[1] for w in world], axis=0)
    got = np.array(B.bbox(cq.Compound.makeCompound(solids)))
    assert got[0] == pytest.approx(lo, abs=0.01) and got[1] == pytest.approx(hi, abs=0.01)

    steps = B.export_step_parts(specs, str(tmp_path / "step"))
    stls = B.export_stl_parts(specs, str(tmp_path / "stl"))
    assert len(steps) == len(stls) == len(specs)
    assert all(os.path.getsize(p) > 1000 for p in steps + stls)
    one = cq.importers.importStep(steps[1]).solids().vals()
    assert len(one) == 1 and B.volume_mm3(one[0]) == pytest.approx(B.volume_mm3(shapes[specs[1]["name"]]), rel=1e-5)


def test_mesh_payload_size(specs, shapes):
    payload = B.mesh_payload(specs)
    assert [p["name"] for p in payload] == [s["name"] for s in specs]
    assert all(p["n_triangles"] > 50 for p in payload)
    assert len(json.dumps(payload)) < 6e6


def test_cached_rebuild_is_fast(specs, shapes):
    import time

    t0 = time.perf_counter()
    again = B.build_all(specs)
    assert time.perf_counter() - t0 < 1.0
    assert all(again[s["name"]] is shapes[s["name"]] for s in specs)


def test_cups_clear_their_arms(specs, shapes):
    """Cup blades straddle the arm eye block without touching it."""
    by = {s["name"]: s for s in specs}
    world = {n: B.place(shapes[n], by[n]["placement"]) for n in by}
    bad = []
    for name, spec in by.items():
        if spec["kind"] != "cup":
            continue
        arm = "Arm_" + name.split("_", 1)[1]
        if arm in by:
            vol = B.interference(world[name], world[arm])
            if vol > 1.0:
                bad.append(f"{name} / {arm}: {vol:.2f} mm3")
    assert bad == []


def test_no_interference_in_the_assembly(specs, shapes):
    """Arms sit in the hub pockets, cups on the arms, nothing else touches: no pair overlaps by > 1 mm3."""
    res = B.assembly_interference(specs, min_volume=1.0)
    listing = [f"{r['a']} / {r['b']} ({r['category']}): {r['volume']:.2f} mm3 at "
               f"{np.round(r['bbox'][0], 1).tolist()}..{np.round(r['bbox'][1], 1).tolist()}" for r in res]
    assert listing == []
