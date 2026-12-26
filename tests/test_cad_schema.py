"""PartSpec schema (docs/SPEC.md 3.1 / 3.2) on synthetic specs: plane mappings, offset / depth
directions, revolve, pattern, splines, arcs, circles, holes, errors."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pusher.cad import build as B  # noqa: E402
from pusher.cad.synth import circle_loop, poly_loop, rect_loop, stadium_loop  # noqa: E402


def part(*features, name="T", kind="coupon"):
    return {"name": name, "kind": kind, "role": "rigid", "placement": None, "features": list(features),
            "print": {"up": [0, 0, 1]}, "meta": {}}


def extrude(loop, plane="XY", offset=0.0, depth=1.0, op="add", name="F", holes=(), pattern=None):
    f = {"name": name, "op": op, "type": "extrude", "plane": plane, "offset": offset, "depth": depth,
         "profile": {"outer": loop, "holes": list(holes)}}
    if pattern:
        f["pattern"] = pattern
    return f


def revolve(loop, axis, plane="XY", op="add", name="R"):
    return {"name": name, "op": op, "type": "revolve", "plane": plane, "profile": {"outer": loop, "holes": []},
            "axis": [list(axis[0]), list(axis[1])]}


def bb(shape):
    lo, hi = B.bbox(shape)
    return np.array(lo), np.array(hi)


def inside(shape, p):
    return bool(shape.isInside(tuple(float(c) for c in p), 1e-6))


# an L: 10 along a, 6 along b, with the 6 x 3 upper-right corner missing -> area 60 - 18 = 42,
# centroid a = (10*3*5 + 4*3*2) / 42, b = (30*1.5 + 12*4.5) / 42  (asymmetric in both directions)
L_PTS = [(0, 0), (10, 0), (10, 3), (4, 3), (4, 6), (0, 6)]
L_AREA = 42.0
L_CA = (30 * 5 + 12 * 2) / 42.0
L_CB = (30 * 1.5 + 12 * 4.5) / 42.0


@pytest.mark.parametrize(
    "plane, to_xyz",
    [
        ("XY", lambda a, b, n: (a, b, n)),
        ("XZ", lambda a, b, n: (a, n, b)),
        ("YZ", lambda a, b, n: (n, a, b)),
    ],
)
@pytest.mark.parametrize("offset, depth", [(0.0, 4.0), (2.5, 1.5), (-7.0, 3.0)])
def test_extrude_plane_mapping_and_direction(plane, to_xyz, offset, depth):
    shape = B.build_part(part(extrude(poly_loop(L_PTS), plane, offset, depth)))
    assert B.is_valid(shape) and len(B.solids_of(shape)) == 1
    assert B.volume_mm3(shape) == pytest.approx(L_AREA * depth, rel=1e-9)
    lo, hi = bb(shape)
    # the sketch spans a in [0, 10], b in [0, 6]; the solid starts at offset and grows along +normal
    assert lo == pytest.approx(np.array(to_xyz(0, 0, offset)), abs=1e-6)
    assert hi == pytest.approx(np.array(to_xyz(10, 6, offset + depth)), abs=1e-6)
    com = np.array(B.centre_of_mass(shape))
    assert com == pytest.approx(np.array(to_xyz(L_CA, L_CB, offset + depth / 2)), abs=1e-6)
    # the notch (a, b) = (7, 4.5) is empty, (2, 4.5) is material
    assert inside(shape, to_xyz(2, 4.5, offset + depth / 2))
    assert not inside(shape, to_xyz(7, 4.5, offset + depth / 2))
    assert not inside(shape, to_xyz(2, 1.0, offset - 0.2))
    assert not inside(shape, to_xyz(2, 1.0, offset + depth + 0.2))


def test_winding_does_not_matter():
    a = B.build_part(part(extrude(poly_loop(L_PTS), "XZ", 1.0, 2.0)))
    b = B.build_part(part(extrude(poly_loop(L_PTS[::-1]), "XZ", 1.0, 2.0)))
    assert B.volume_mm3(a) == pytest.approx(B.volume_mm3(b), rel=1e-12)
    assert B.volume_mm3(a) > 0
    assert bb(a)[0] == pytest.approx(bb(b)[0], abs=1e-9) and bb(a)[1] == pytest.approx(bb(b)[1], abs=1e-9)
    # a hole wound either way is still a hole
    for hole_pts in ([(1, 1), (3, 1), (3, 2), (1, 2)], [(1, 2), (3, 2), (3, 1), (1, 1)]):
        s = B.build_part(part(extrude(poly_loop(L_PTS), "XY", 0, 1.0, holes=[poly_loop(hole_pts)])))
        assert B.volume_mm3(s) == pytest.approx(L_AREA - 2.0, rel=1e-9)
        assert not inside(s, (2, 1.5, 0.5))


def test_circle_and_holes():
    s = B.build_part(part(extrude(circle_loop((3, -2), 5.0), "XY", 0, 2.0,
                                  holes=[circle_loop((3, -2), 2.0), rect_loop(6.0, -2.5, 7.0, -1.5)])))
    assert B.volume_mm3(s) == pytest.approx((math.pi * (25 - 4) - 1.0) * 2.0, rel=1e-9)
    lo, hi = bb(s)
    assert lo == pytest.approx([-2, -7, 0], abs=1e-6) and hi == pytest.approx([8, 3, 2], abs=1e-6)
    assert not inside(s, (3, -2, 1)) and not inside(s, (6.5, -2, 1)) and inside(s, (0, -2, 1))


def test_three_point_arcs():
    r, half = 2.0, 5.0
    s = B.build_part(part(extrude(stadium_loop((-half, 0), (half, 0), r), "YZ", -1.0, 2.0)))
    assert B.volume_mm3(s) == pytest.approx((math.pi * r * r + 4 * half * r) * 2.0, rel=1e-9)
    lo, hi = bb(s)
    assert lo == pytest.approx([-1, -half - r, -r], abs=1e-6) and hi == pytest.approx([1, half + r, r], abs=1e-6)
    # a C-shaped wall from two three-point arcs (like the cup wall): annulus sector of 270 deg
    ro, ri, ang = 10.0, 8.0, math.radians(135)
    p = lambda rr, a: [rr * math.cos(a), rr * math.sin(a)]
    loop = {"start": p(ro, ang), "segs": [
        {"type": "arc", "via": p(ro, math.pi), "to": p(ro, -ang)},
        {"type": "line", "to": p(ri, -ang)},
        {"type": "arc", "via": p(ri, math.pi), "to": p(ri, ang)},
        {"type": "line", "to": p(ro, ang)},
    ]}
    c = B.build_part(part(extrude(loop, "XY", 0, 3.0)))
    assert B.volume_mm3(c) == pytest.approx(0.5 * (2 * math.pi - 2 * ang) * (ro * ro - ri * ri) * 3.0, rel=1e-9)
    assert inside(c, (-9, 0, 1.5)) and not inside(c, (9, 0, 1.5)) and not inside(c, (0, 0, 1.5))


def test_spline_interpolates_fit_points():
    # a band between two sine-shaped sides, like an arm: thickness 2 measured along b
    xs = np.linspace(0, 60, 25)
    lower = [[float(x), float(4 * math.sin(x / 12.0))] for x in xs]
    upper = [[float(x), float(4 * math.sin(x / 12.0) + 2.0)] for x in xs[::-1]]
    loop = {"start": lower[0], "segs": [
        {"type": "spline", "pts": lower[1:]},
        {"type": "line", "to": upper[0]},
        {"type": "spline", "pts": upper[1:]},
        {"type": "line", "to": lower[0]},
    ]}
    s = B.build_part(part(extrude(loop, "XY", -6.0, 12.0)))
    assert B.is_valid(s) and len(B.solids_of(s)) == 1
    # both sides are the same curve shifted by 2 -> area is exactly 2 * 60 whatever the spline does
    assert B.volume_mm3(s) == pytest.approx(2.0 * 60.0 * 12.0, rel=1e-6)
    # the surface passes through the fit points: just inside / outside of each
    for x, y in lower[2:-2:3]:
        assert inside(s, (x, y + 0.02, 0.0)) and not inside(s, (x, y - 0.02, 0.0))
    for x, y in upper[2:-2:3]:
        assert inside(s, (x, y - 0.02, 0.0)) and not inside(s, (x, y + 0.02, 0.0))
    # the mesh volume agrees: the default OCC volume integration is ~5 % off for such faces
    v, t = B.tessellate(s, 0.005, 0.05)
    p = v.astype(float)[t]
    mesh_vol = float(np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6)
    assert mesh_vol == pytest.approx(B.volume_mm3(s), rel=2e-3)


def test_closed_spline_loop():
    r = 7.0
    pts = [[r * math.cos(a), r * math.sin(a)] for a in np.linspace(0, 2 * math.pi, 25)]
    pts[-1] = pts[0]
    s = B.build_part(part(extrude({"start": pts[0], "segs": [{"type": "spline", "pts": pts[1:]}]}, "XY", 0, 1.0)))
    assert B.volume_mm3(s) == pytest.approx(math.pi * r * r, rel=2e-3)


@pytest.mark.parametrize(
    "plane, to_xyz",
    [("XY", lambda a, b: (a, b, 0.0)), ("XZ", lambda a, b: (a, 0.0, b)), ("YZ", lambda a, b: (0.0, a, b))],
)
def test_revolve_axis_in_sketch_plane(plane, to_xyz):
    # ring: rectangle a in [3, 5], b in [1, 4] about the sketch b axis shifted to a = 1 -> radii 2 .. 4
    s = B.build_part(part(revolve(rect_loop(3, 1, 5, 4), [(1, 0), (1, 1)], plane)))
    assert B.is_valid(s) and len(B.solids_of(s)) == 1
    assert B.volume_mm3(s) == pytest.approx(math.pi * (16 - 4) * 3.0, rel=1e-9)
    assert inside(s, to_xyz(4, 2.5)) and inside(s, to_xyz(-2, 2.5))       # both sides of the axis
    assert not inside(s, to_xyz(1, 2.5))                                 # the bore
    assert not inside(s, to_xyz(4, 0.5)) and not inside(s, to_xyz(4, 4.5))
    lo, hi = bb(s)
    c_lo, c_hi = np.array(to_xyz(-3, 1)), np.array(to_xyz(5, 4))
    axis_dir = np.array(to_xyz(0, 1)) - np.array(to_xyz(0, 0))
    k = int(np.argmax(np.abs(axis_dir)))                                 # the axis coordinate: 1 .. 4
    assert lo[k] == pytest.approx(1.0, abs=1e-6) and hi[k] == pytest.approx(4.0, abs=1e-6)
    assert (hi - lo)[[i for i in range(3) if i != k]] == pytest.approx([8.0, 8.0], abs=1e-5)
    assert c_lo is not None and c_hi is not None


def test_revolve_oblique_axis_and_rounding_snap():
    # a screw hole whose axis lies obliquely in the sketch plane; the profile edge "on" the axis is
    # 1e-4 off because of coordinate rounding (this used to make OCC refuse the revolve)
    d = np.array([math.cos(0.7), math.sin(0.7)])
    n = np.array([-d[1], d[0]])
    o = np.array([40.0, 20.0])
    r, length = 1.7, 5.0
    pts = [o + 1e-4 * n, o + r * n, o + r * n + length * d, o + length * d - 1e-4 * n]
    pts = [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in pts]
    hole = revolve(poly_loop(pts), [(o - d).tolist(), (o + (length + 1) * d).tolist()], "XY", op="cut", name="Hole")
    block = extrude(rect_loop(30, 10, 55, 35), "XY", -6, 12, name="Block")
    s, rep = B.build_part_with_report(part(block, hole))
    assert B.is_valid(s) and len(B.solids_of(s)) == 1
    assert B.volume_mm3(s) == pytest.approx(25 * 25 * 12 - math.pi * r * r * length, rel=1e-5)
    mid = o + 0.5 * length * d
    assert not inside(s, (mid[0], mid[1], 0.0)) and not inside(s, (mid[0], mid[1], 1.5))
    assert inside(s, (mid[0], mid[1], 1.9))
    assert [r_["warning"] for r_ in rep] == [None, None, None]


def test_revolve_dome_is_step_safe():
    """An arc ending on the axis makes a generic surface of revolution, which does not survive STEP."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_SurfaceOfRevolution

    loop = {"start": [0, 0], "segs": [
        {"type": "line", "to": [11.25, 0]}, {"type": "line", "to": [11.25, 18.0]},
        {"type": "arc", "via": [8.4375, 21.8], "to": [0, 24.0]}, {"type": "line", "to": [0, 0]}]}
    s = B.build_part(part(revolve(loop, [(0, 0), (0, 1)], "XZ"), kind="puck"))
    assert B.is_valid(s)
    assert 7157 < B.volume_mm3(s) < math.pi * 11.25 ** 2 * 24
    assert all(BRepAdaptor_Surface(f.wrapped).GetType() != GeomAbs_SurfaceOfRevolution for f in s.Faces())
    lo, hi = bb(s)
    assert lo == pytest.approx([-11.25, -11.25, 0], abs=1e-4) and hi[:2] == pytest.approx([11.25, 11.25], abs=1e-4)
    # the arc's centre is off the axis, so it rises slightly above its end point (0, 24) on the way
    assert 24.0 - 1e-6 <= hi[2] < 24.3


def test_revolve_errors():
    with pytest.raises(B.CadBuildError) as e:
        B.build_part(part(revolve(rect_loop(-1, 0, 2, 3), [(0, 0), (0, 1)], "XY", name="Cross")))
    assert e.value.part == "T" and e.value.feature == "Cross" and "axis" in str(e.value)
    with pytest.raises(B.CadBuildError):
        B.build_part(part(revolve(rect_loop(1, 0, 2, 3), [(0, 0), (0, 0)], "XY")))


def test_pattern_add_and_cut():
    base = extrude(rect_loop(0, 0, 30, 10), "XY", 0, 4.0, name="Base")
    ridges = extrude(rect_loop(2, 0, 2.5, 10), "XY", 3.95, 0.45, name="Ridges",
                     pattern={"dir": [2.0, 0, 0], "count": 7})
    ticks = extrude(rect_loop(1, 4, 1.4, 6), "XZ", 0.0, 0.3, op="cut", name="Ticks",
                    pattern={"dir": [0, 0, -1.0], "count": 3})
    s, rep = B.build_part_with_report(part(base, ridges))
    assert B.is_valid(s) and len(B.solids_of(s)) == 1
    assert B.volume_mm3(s) == pytest.approx(1200 + 7 * 0.5 * 10 * 0.4, rel=1e-7)
    assert rep[1]["copies"] == 7 and rep[1]["warning"] is None
    lo, hi = bb(s)
    assert hi == pytest.approx([30, 10, 4.4], abs=1e-6)
    for k in range(7):
        assert inside(s, (2.25 + 2 * k, 5, 4.2))
        assert not inside(s, (3.25 + 2 * k, 5, 4.2))
    # cut pattern along -Z of the part on plane XZ (sketch b is Z): pockets at z = 4..6, 3..5, 2..4 -> 0.4 x 0.3 deep
    s2, rep2 = B.build_part_with_report(part(base, ticks))
    # copies at z in [4,6] (touches only the top face), [3,5], [2,4]; they overlap, the union inside the
    # base is z in [2, 4]: removed 0.4 * 0.3 * 2
    assert B.volume_mm3(s2) == pytest.approx(1200 - 0.4 * 0.3 * 2.0, rel=1e-7)
    assert rep2[1]["copies"] == 3
    assert not inside(s2, (1.2, 0.15, 3.5)) and inside(s2, (1.2, 0.15, 1.5)) and inside(s2, (1.2, 0.45, 3.5))


def test_overlapping_pattern_copies_count_once():
    base = extrude(rect_loop(0, 0, 20, 4), "XY", 0, 1.0)
    bars = extrude(rect_loop(0, 0, 3, 4), "XY", 1.0, 1.0, name="Bars", pattern={"dir": [2.0, 0, 0], "count": 4})
    s = B.build_part(part(base, bars))
    assert B.volume_mm3(s) == pytest.approx(80 + 9 * 4, rel=1e-7)     # copies overlap: x in [0, 9]


def test_feature_order_matters():
    block = extrude(rect_loop(0, 0, 10, 10), "XY", 0, 5.0, name="Block")
    hole = extrude(circle_loop((5, 5), 2), "XY", -1, 7.0, op="cut", name="Hole")
    plug = extrude(circle_loop((5, 5), 1), "XY", 0, 5.0, op="add", name="Plug")
    a = B.build_part(part(block, hole, plug))
    b = B.build_part(part(block, plug, hole))
    assert B.volume_mm3(a) == pytest.approx(500 - math.pi * 4 * 5 + math.pi * 5, rel=1e-7)
    assert B.volume_mm3(b) == pytest.approx(500 - math.pi * 4 * 5, rel=1e-7)
    assert len(B.solids_of(a)) == 2          # the plug floats in the hole
    rep = B.build_part_with_report(part(block, hole, plug))[1]
    assert any("separate solids" in (r["warning"] or "") for r in rep)


def test_near_coincident_faces_from_rounded_coordinates():
    """Ridges whose end faces are meant to be flush with the block sides but are 1e-4 off (rounding)."""
    ang = 0.5567
    d = np.array([math.cos(ang), math.sin(ang)])
    n = np.array([-d[1], d[0]])
    o = np.array([40.0, 15.0])
    rnd = lambda p: [round(float(p[0]), 4), round(float(p[1]), 4)]
    block = [o, o + 9.5 * d, o + 9.5 * d + 8.0 * n, o + 8.0 * n]
    ridge = [o + 0.6 * n, o + 9.5 * d + 0.6 * n, o + 9.5 * d + 1.02 * n, o + 1.02 * n]
    s, rep = B.build_part_with_report(part(
        extrude(poly_loop([rnd(p) for p in block]), "XY", -6, 12, name="Block"),
        extrude(poly_loop([rnd(p) for p in ridge]), "XY", 5.95, 0.45, name="Ridges",
                pattern={"dir": [round(float(n[0]), 5), round(float(n[1]), 5), 0.0], "count": 7}),
    ))
    assert B.is_valid(s) and len(B.solids_of(s)) == 1
    assert B.volume_mm3(s) == pytest.approx(9.5 * 8.0 * 12 + 7 * 9.5 * 0.42 * 0.4, rel=2e-5)
    assert all(r["warning"] is None for r in rep)


def test_warnings_and_errors():
    block = extrude(rect_loop(0, 0, 10, 10), "XY", 0, 5.0, name="Block")
    miss = extrude(rect_loop(20, 20, 21, 21), "XY", 0, 5.0, op="cut", name="Miss")
    s, rep = B.build_part_with_report(part(block, miss))
    assert B.volume_mm3(s) == pytest.approx(500)
    assert rep[1]["warning"] == "cut removed no material"
    assert B.report_warnings(rep) == ["Miss: cut removed no material"]
    inner = extrude(rect_loop(1, 1, 2, 2), "XY", 1, 1.0, op="add", name="Inner")
    assert B.build_part_with_report(part(block, inner))[1][1]["warning"] == "add contributed no material"

    def fails(*features, feature=None, text=None):
        with pytest.raises(B.CadBuildError) as e:
            B.build_part(part(*features, name="Bad"))
        assert e.value.part == "Bad"
        if feature is not None:
            assert e.value.feature == feature
        if text is not None:
            assert text in str(e.value)

    fails(miss, feature="Miss", text="first feature is a cut")
    fails(block, extrude(rect_loop(-1, -1, 11, 11), "XY", -1, 7.0, op="cut", name="All"), feature="All", text="empty")
    fails(extrude(rect_loop(0, 0, 1, 1), "AB", name="P"), feature="P", text="plane")
    fails(extrude(rect_loop(0, 0, 1, 1), "XY", depth=0.0, name="D"), feature="D", text="depth")
    fails(extrude(rect_loop(0, 0, 1, 1), "XY", depth=-2.0, name="D"), feature="D")
    fails(dict(extrude(rect_loop(0, 0, 1, 1)), op="glue", name="O"), feature="O", text="op")
    fails(dict(extrude(rect_loop(0, 0, 1, 1)), type="loft", name="Ty"), feature="Ty", text="type")
    fails(extrude(circle_loop((0, 0), 0.0), name="C"), feature="C", text="radius")
    fails(extrude(poly_loop([(0, 0), (4, 4), (4, 0), (0, 4)]), name="Bow"), feature="Bow")     # self-intersecting
    fails(extrude({"start": [0, 0], "segs": [{"type": "zigzag", "to": [1, 1]}]}, name="S"), feature="S", text="segment")
    fails(extrude({"start": [0, float("nan")], "segs": [{"type": "line", "to": [1, 1]}]}, name="N"), feature="N")
    with pytest.raises(B.CadBuildError):
        B.build_part(part(name="Empty"))


def test_unclosed_loop_is_closed_and_tiny_gap_snapped():
    open_loop = {"start": [0, 0], "segs": [{"type": "line", "to": [4, 0]}, {"type": "line", "to": [4, 3]}]}
    s = B.build_part(part(extrude(open_loop, "XY", 0, 2.0)))
    assert B.volume_mm3(s) == pytest.approx(0.5 * 4 * 3 * 2.0)
    gap = {"start": [0, 0], "segs": [{"type": "line", "to": [4, 0]}, {"type": "line", "to": [4, 3]},
                                     {"type": "line", "to": [0, 3]}, {"type": "line", "to": [0, 4e-7]}]}
    assert B.volume_mm3(B.build_part(part(extrude(gap, "XY", 0, 2.0)))) == pytest.approx(24.0)


def test_volume_integration_is_accurate_for_spline_faces():
    """Regression: BRepGProp.VolumeProperties is several percent off for extruded splines."""
    xs = np.linspace(0, 70, 22)
    lower = [[float(x), float(0.012 * x * x)] for x in xs]
    upper = [[float(x), float(0.012 * x * x + 3.0)] for x in xs[::-1]]
    loop = {"start": lower[0], "segs": [{"type": "spline", "pts": lower[1:]}, {"type": "line", "to": upper[0]},
                                        {"type": "spline", "pts": upper[1:]}, {"type": "line", "to": lower[0]}]}
    s = B.build_part(part(extrude(loop, "XY", -6, 12)))
    assert B.volume_mm3(s) == pytest.approx(3.0 * 70.0 * 12.0, rel=1e-6)
    assert np.array(B.centre_of_mass(s))[2] == pytest.approx(0.0, abs=1e-6)
