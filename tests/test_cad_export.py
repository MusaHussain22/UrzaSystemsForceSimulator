"""Placement and exports: STEP assembly (named products at world placement, round trip), per-part STEP
(local coordinates), STL (print orientation, resting on z = 0)."""
import os
import re
import struct
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cadquery as cq  # noqa: E402

from pusher.cad import build as B  # noqa: E402
from pusher.cad import synth as S  # noqa: E402
from pusher.cad.synth import circle_loop, poly_loop, rect_loop  # noqa: E402

L_PTS = [(0, 0), (10, 0), (10, 3), (4, 3), (4, 6), (0, 6)]


def l_part(name, placement=None, up=(0, 0, 1), depth=2.0):
    return {"name": name, "kind": "coupon", "role": "rigid", "placement": placement,
            "features": [{"name": "L", "op": "add", "type": "extrude", "plane": "XY", "offset": 0.0, "depth": depth,
                          "profile": {"outer": poly_loop(L_PTS), "holes": []}}],
            "print": {"up": list(up)}, "meta": {}}


def small_set():
    """Arm (splines, revolve cut, pattern), cup (arcs, XZ blades), puck (revolve), two L blocks."""
    return [
        S.synth_arm("Arm_A", place=S.placement((10, 20, 30), yaw=35, pitch=20, roll=90)),
        S.synth_cup("Cup_A", place=S.placement((80, -10, 40), yaw=10, pitch=160)),
        S.synth_puck("Puck_A", place=S.placement((-40, 5, 0), roll=30)),
        l_part("Block_1", S.placement((0, -60, 5), yaw=90)),
        l_part("Block_2", S.placement((0, -90, 5), yaw=-45, pitch=30)),      # same geometry as Block_1
    ]


def read_stl(path):
    with open(path, "rb") as fh:
        header = fh.read(80)
        (n,) = struct.unpack("<I", fh.read(4))
        rec = np.frombuffer(fh.read(), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    assert len(rec) == n
    return header, rec


def test_place_matches_the_placement_matrix():
    pl = {"origin": [5.0, -3.0, 7.0], "x": [0.0, 1.0, 0.0], "y": [0.0, 0.0, 1.0], "z": [1.0, 0.0, 0.0]}
    local = B.build_part(l_part("P"))
    world = B.place(local, pl)
    # local (a, b, c) -> world origin + a*x + b*y + c*z = (5 + c, -3 + a, 7 + b)
    lo, hi = B.bbox(world)
    assert np.array(lo) == pytest.approx([5, -3, 7], abs=1e-9) and np.array(hi) == pytest.approx([7, 7, 13], abs=1e-9)
    assert B.volume_mm3(world) == pytest.approx(B.volume_mm3(local), rel=1e-12)
    assert world.isInside((6.0, -1.0, 11.5), 1e-6) and not world.isInside((6.0, 4.0, 11.5), 1e-6)     # the L notch
    assert B.place(local, None).wrapped.IsSame(local.wrapped) or B.volume_mm3(B.place(local, None)) > 0
    for bad in ({"origin": [0, 0, 0], "x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, -1]},      # left-handed
                {"origin": [0, 0, 0], "x": [1, 0, 0], "y": [0, 2, 0], "z": [0, 0, 1]},       # not unit
                {"origin": [0, 0, 0], "x": [1, 0, 0], "y": [1, 0, 0], "z": [0, 0, 1]}):      # not orthogonal
        with pytest.raises(ValueError):
            B.place(local, bad)


def test_step_assembly_round_trip(tmp_path):
    specs = small_set()
    path = B.export_step_assembly(specs, str(tmp_path / "out" / "assembly.step"), assembly_name="TestAssy")
    assert os.path.getsize(path) > 10_000
    text = open(path, errors="replace").read()
    products = re.findall(r"PRODUCT\('([^']*)'", text)
    for spec in specs:                                     # every part is its own named product
        assert products.count(spec["name"]) == 1, spec["name"]
    assert "TestAssy" in products
    assert len(re.findall(r"NEXT_ASSEMBLY_USAGE_OCCURRENCE", text)) == len(specs)
    assert "MILLI" in text.upper()                          # millimetres

    solids = cq.importers.importStep(path).solids().vals()
    assert len(solids) == len(specs)
    shapes = B.build_all(specs)
    expect = sorted(B.volume_mm3(shapes[s["name"]]) for s in specs)
    got = sorted(B.volume_mm3(x) for x in solids)
    assert got == pytest.approx(expect, rel=1e-5)
    assert all(x.isValid() for x in solids)
    # world placement: each re-imported solid sits where place() puts the part
    world_boxes = [np.array(B.bbox(B.place(shapes[s["name"]], s["placement"]))) for s in specs]
    for sol in solids:
        box = np.array(B.bbox(sol))
        assert min(float(np.abs(box - wb).max()) for wb in world_boxes) < 1e-3


def test_step_assembly_extra_shapes_and_shared_geometry(tmp_path):
    specs = small_set()[3:]
    extra = {"Context_Box": cq.Solid.makeBox(5, 6, 7)}
    path = B.export_step_assembly(specs, str(tmp_path / "a.step"), extra_shapes=extra, share_identical=True)
    text = open(path, errors="replace").read()
    assert "Context_Box" in text and "Block_1" in text and "Block_2" in text
    solids = cq.importers.importStep(path).solids().vals()
    assert len(solids) == 3
    assert sum(B.volume_mm3(x) for x in solids) == pytest.approx(2 * 42.0 * 2.0 + 210.0, rel=1e-6)
    with pytest.raises(ValueError):
        B.export_step_assembly([specs[0], specs[0]], str(tmp_path / "dup.step"))


def test_step_parts_are_in_local_coordinates(tmp_path):
    specs = small_set()
    paths = B.export_step_parts(specs, str(tmp_path / "parts"))
    assert [os.path.basename(p) for p in paths] == [s["name"] + ".step" for s in specs]
    shapes = B.build_all(specs)
    for spec, path in zip(specs, paths):
        text = open(path, errors="replace").read()
        assert re.findall(r"PRODUCT\('([^']*)'", text) == [spec["name"]]
        solids = cq.importers.importStep(path).solids().vals()
        assert len(solids) == 1 and solids[0].isValid()
        local = shapes[spec["name"]]
        assert B.volume_mm3(solids[0]) == pytest.approx(B.volume_mm3(local), rel=1e-5)
        assert np.array(B.bbox(solids[0])) == pytest.approx(np.array(B.bbox(local)), abs=1e-4)      # not placed


@pytest.mark.parametrize(
    "up, size_xyz",
    [((0, 0, 1), (10, 6, 2)), ((0, 0, -1), (10, 6, 2)), ((0, 1, 0), None), ((0, -1.0, 0), None), ((1, 0, 0), None),
     ((0.6, 0, 0.8), None)],
)
def test_stl_print_orientation(tmp_path, up, size_xyz):
    spec = l_part("Print", S.placement((50, 60, 70), yaw=33), up=up)
    (path,) = B.export_stl_parts([spec], str(tmp_path / "stl"))
    assert os.path.basename(path) == "Print.stl"
    header, rec = read_stl(path)
    assert header.startswith(b"Print")
    v = rec["v"].reshape(-1, 3).astype(float)
    assert v[:, 2].min() == pytest.approx(0.0, abs=1e-6)                       # rests on the bed
    # height on the bed = extent of the local part along "up"
    local = np.array([[a, b, c] for a, b in L_PTS for c in (0.0, 2.0)])
    u = np.array(up, float) / np.linalg.norm(up)
    assert v[:, 2].max() == pytest.approx(float(np.ptp(local @ u)), abs=1e-4)
    if size_xyz is not None:
        assert np.ptp(v, axis=0) == pytest.approx(size_xyz, abs=1e-4)
    # which side is down: for up = +Z the L's bottom face (local z = 0) is on the bed with the notch at b > 3
    tri = rec["v"].astype(float)
    vol = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6)
    assert vol == pytest.approx(42.0 * 2.0, rel=1e-6)                           # closed, outward-wound mesh
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    assert np.abs(nrm - rec["n"]).max() < 1e-4
    # the face that was at local "up" extreme now has normal +Z at the top
    top = tri[np.all(np.abs(tri[:, :, 2] - v[:, 2].max()) < 1e-5, axis=1)]
    if abs(u[2]) == 1.0 or abs(u[1]) == 1.0 or abs(u[0]) == 1.0:
        assert len(top) > 0
        assert np.cross(top[:, 1] - top[:, 0], top[:, 2] - top[:, 0])[:, 2].min() > 0


def test_stl_up_axis_is_not_mirrored(tmp_path):
    """A part asymmetric along its print axis: tall boss on the local -Y side must end up at the bottom
    for up = +Y and at the top for up = -Y."""
    feats = [
        {"name": "Plate", "op": "add", "type": "extrude", "plane": "XZ", "offset": 0.0, "depth": 2.0,
         "profile": {"outer": rect_loop(0, 0, 20, 10), "holes": []}},
        {"name": "Boss", "op": "add", "type": "extrude", "plane": "XZ", "offset": -6.0, "depth": 6.0,
         "profile": {"outer": circle_loop((5, 5), 2.0), "holes": []}},
    ]
    for up, boss_low in (((0, 1, 0), True), ((0, -1, 0), False)):
        spec = {"name": "Asym", "kind": "cup", "role": "rigid", "placement": None, "features": feats,
                "print": {"up": list(up)}, "meta": {}}
        (path,) = B.export_stl_parts([spec], str(tmp_path / ("a" if boss_low else "b")))
        _, rec = read_stl(path)
        v = rec["v"].reshape(-1, 3).astype(float)
        assert v[:, 2].min() == pytest.approx(0.0, abs=1e-6) and v[:, 2].max() == pytest.approx(8.0, abs=1e-4)
        # the 20 x 10 plate is 2 thick: it is the wide part
        wide_z = v[(np.abs(v[:, 0]) > 15) | (np.abs(v[:, 1]) > 15) | (np.ptp(v[:, :2], axis=0).max() < 0), 2]
        plate_z = v[np.linalg.norm(v[:, :2] - v[:, :2].mean(axis=0), axis=1) > 8.0, 2]
        assert (plate_z.min() >= 6.0 - 1e-4) == boss_low
        assert wide_z is not None


def test_real_like_set_exports(tmp_path):
    specs = S.synth_set()
    path = B.export_step_assembly(specs, str(tmp_path / "all.step"))
    text = open(path, errors="replace").read()
    products = re.findall(r"PRODUCT\('([^']*)'", text)
    assert all(s["name"] in products for s in specs)
    solids = cq.importers.importStep(path).solids().vals()
    shapes = B.build_all(specs)
    assert len(solids) == sum(len(B.solids_of(sh)) for sh in shapes.values()) == len(specs)
    assert sum(B.volume_mm3(x) for x in solids) == pytest.approx(sum(B.volume_mm3(sh) for sh in shapes.values()), rel=1e-4)
    stls = B.export_stl_parts(specs, str(tmp_path / "stl"))
    assert len(stls) == len(specs)
    for spec, p in zip(specs, stls):
        _, rec = read_stl(p)
        tri = rec["v"].astype(float)
        vol = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6)
        assert vol == pytest.approx(B.volume_mm3(shapes[spec["name"]]), rel=5e-3), spec["name"]
        assert tri[:, :, 2].min() == pytest.approx(0.0, abs=1e-5)
