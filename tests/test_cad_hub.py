"""Hub block (docs/SPEC.md 3.3): fitted top / underside surfaces, outline, windows, seats, "hole", "under_z"."""
import copy
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pusher.cad import build as B  # noqa: E402
from pusher.cad import synth as S  # noqa: E402
from pusher.cad.synth import circle_loop, poly_loop, rect_loop  # noqa: E402


def inside(shape, p):
    return bool(shape.isInside(tuple(float(c) for c in p), 1e-6))


def dome(x, y):
    """Smooth roof with slopes up to ~60 deg at the corners of a 110 x 130 footprint."""
    return -0.0115 * (np.asarray(x, float) ** 2 + 0.9 * np.asarray(y, float) ** 2)


def gap(x, y):
    """Underside distance below the top: 5 .. 12 mm."""
    return 5.0 + 7.0 * ((np.asarray(x, float) / 60.0) ** 2 + (np.asarray(y, float) / 70.0) ** 2) / 2.0


def u_outline():
    return {"outer": poly_loop([(-55, -62), (-30, -62), (-30, 30), (30, 30), (30, -62), (55, -62), (55, 62), (-55, 62)]),
            "holes": []}


def make_hub(under=True, seats=(), windows=(), step=3.0, outline=None, thickness=5.0, name="Hub"):
    gx = np.arange(-63.0, 63.0 + 1e-9, step)
    gy = np.arange(-72.0, 72.0 + 1e-9, step)
    xx, yy = np.meshgrid(gx, gy)
    top = dome(xx, yy)
    hub = {"grid_x": gx.tolist(), "grid_y": gy.tolist(), "top_z": top.tolist(), "thickness": thickness,
           "outline": outline or u_outline(), "windows": list(windows), "seats": list(seats)}
    if under:
        hub["under_z"] = (top - gap(xx, yy)).tolist()
    return {"name": name, "kind": "hub", "role": "rigid", "placement": None, "features": [], "hub": hub,
            "print": {"up": [0, 0, -1]}, "meta": {}}


def seat_at(x, y, name="Arm_A", depth=2.5, length=16.0, width=12.0, hole_d=2.6, hole_shift=None, skew=0.0):
    """Seat whose landing centre lies ``depth`` (along z) above the underside, i.e. inside the hub.
    The landing follows the local slope of the roof in x; ``skew`` (rad) tilts it further about Y."""
    tilt = math.atan(-0.023 * x) + skew
    n = np.array([math.sin(tilt), 0.0, -math.cos(tilt)])
    u = np.array([math.cos(tilt), 0.0, math.sin(tilt)])
    w = np.cross(n, u)
    o = np.array([x, y, float(dome(x, y) - gap(x, y)) + depth])
    d = {"name": name, "origin": o.tolist(), "u": u.tolist(), "n": n.tolist(), "w": w.tolist(),
         "length": length, "width": width, "hole_d": hole_d}
    if hole_shift is not None:
        d["hole"] = (o + hole_shift * u - 1.7 * n).tolist()      # any point on the wanted axis
    return d


def numeric_volume(top_fn, under_fn, region, step=0.25):
    import shapely

    x0, y0, x1, y1 = region.bounds
    xs = np.arange(x0, x1, step) + step / 2
    ys = np.arange(y0, y1, step) + step / 2
    xx, yy = np.meshgrid(xs, ys)
    m = shapely.contains_xy(region, xx, yy)
    return float((top_fn(xx[m], yy[m]) - under_fn(xx[m], yy[m])).sum() * step * step)


def test_under_z_two_surfaces_steep():
    spec = make_hub(under=True)
    top, under, info = B.hub_surfaces(spec)
    # contract: both surfaces within 0.15 mm of the grid inside the outline
    assert info["under_from"] == "under_z"
    assert info["top_dev"] <= 0.15 and info["under_dev"] <= 0.15
    assert 5.0 <= info["min_gap"] and info["max_gap"] <= 12.5
    # slopes really are steep in the corners (about 60 deg)
    slope = math.degrees(math.atan(float(np.hypot(0.023 * 55, 0.0207 * 62))))
    assert slope > 58
    # the fit is also right between the grid points
    rng = np.random.default_rng(3)
    px, py = rng.uniform(-54, 54, 400), rng.uniform(-61, 61, 400)
    assert np.max(np.abs(top.z(px, py) - dome(px, py))) < 0.15
    assert np.max(np.abs(under.z(px, py) - (dome(px, py) - gap(px, py)))) < 0.15

    shape, rep = B.build_part_with_report(spec)
    assert B.is_valid(shape) and len(B.solids_of(shape)) == 1
    region = B._hub_region(spec["hub"])
    est = numeric_volume(dome, lambda x, y: dome(x, y) - gap(x, y), region)
    assert B.volume_mm3(shape) == pytest.approx(est, rel=5e-3)
    assert B.report_warnings(rep) == []
    # material lies between the two surfaces, thickness follows under_z (5 mm in the middle, ~9 at a corner)
    for x, y in [(-42, -40), (45, 50), (0, 45), (-50, 58), (52, -58)]:
        zt, zu = float(dome(x, y)), float(dome(x, y) - gap(x, y))
        assert inside(shape, (x, y, zt - 0.3)) and inside(shape, (x, y, zu + 0.3))
        assert not inside(shape, (x, y, zt + 0.3)) and not inside(shape, (x, y, zu - 0.3))
    assert not inside(shape, (0, 0, float(dome(0, 0)) - 2.0))            # the U opening
    lo, hi = B.bbox(shape)
    assert lo[0] == pytest.approx(-55, abs=1e-5) and hi[0] == pytest.approx(55, abs=1e-5)
    assert lo[1] == pytest.approx(-62, abs=1e-5) and hi[1] == pytest.approx(62, abs=1e-5)


def test_thickness_fallback_without_under_z():
    spec = make_hub(under=False, thickness=5.0)
    top, under, info = B.hub_surfaces(spec)
    assert info["under_from"] == "thickness"
    assert info["min_gap"] == pytest.approx(5.0, abs=1e-9) and info["max_gap"] == pytest.approx(5.0, abs=1e-9)
    shape = B.build_hub(spec)
    assert B.is_valid(shape) and len(B.solids_of(shape)) == 1
    region = B._hub_region(spec["hub"])
    assert B.volume_mm3(shape) == pytest.approx(region.area * 5.0, rel=5e-3)      # shifted along z: area * t
    assert inside(shape, (-42, 0, float(dome(-42, 0)) - 4.7)) and not inside(shape, (-42, 0, float(dome(-42, 0)) - 5.3))
    # under_z, when present, wins over thickness
    with_under = B.build_hub(make_hub(under=True, thickness=5.0))
    assert B.volume_mm3(with_under) > B.volume_mm3(shape) * 1.2


def test_windows_are_through_cuts():
    wins = [{"outer": rect_loop(36, -20, 48, 10), "holes": []}, {"outer": circle_loop((-42, 40), 5.0), "holes": []}]
    plain = B.build_hub(make_hub(under=True))
    shape, rep = B.build_part_with_report(make_hub(under=True, windows=wins))
    assert B.is_valid(shape) and len(B.solids_of(shape)) == 1
    from shapely.geometry import Point, box

    lost = numeric_volume(dome, lambda x, y: dome(x, y) - gap(x, y), box(36, -20, 48, 10)) + numeric_volume(
        dome, lambda x, y: dome(x, y) - gap(x, y), Point(-42, 40).buffer(5.0, 64))
    assert B.volume_mm3(plain) - B.volume_mm3(shape) == pytest.approx(lost, rel=2e-2)
    for x, y in [(42, -5), (-42, 40)]:
        z = float(dome(x, y) - gap(x, y) / 2)
        assert not inside(shape, (x, y, z)) and inside(plain, (x, y, z))
    assert [r["feature"] for r in rep] == ["surfaces", "outline", "windows", "seats"][:3] + ["<clean>"]


@pytest.mark.parametrize("skew_deg", [0.0, 6.0])
def test_seat_pocket_and_hole_through_origin(skew_deg):
    x, y = -42.0, 10.0
    seat = seat_at(x, y, skew=math.radians(skew_deg))
    plain = B.build_hub(make_hub(under=True))
    shape, rep = B.build_part_with_report(make_hub(under=True, seats=[seat]))
    assert B.is_valid(shape) and len(B.solids_of(shape)) == 1
    assert B.volume_mm3(shape) < B.volume_mm3(plain) - 100.0
    o, n, u, w = (np.array(seat[k]) for k in ("origin", "n", "u", "w"))
    # pocket: nothing on the +n side of the landing inside the rectangle, material right behind it
    for du, dw in [(0, 4.5), (6.5, -4.5), (-6.5, 4.5), (7.5, 0)]:
        p = o + du * u + dw * w
        assert not inside(shape, p + 0.2 * n), (du, dw)
        assert inside(shape, p - 0.2 * n), (du, dw)
        assert inside(plain, p + 0.2 * n)
    # beside the rectangle (across its width, where the pocket prism cannot reach) the hub is untouched
    for du, dw in [(0, 7.5), (0, -7.5)]:
        p = o + du * u + dw * w
        zu = float(dome(p[0], p[1]) - gap(p[0], p[1]))
        assert inside(shape, (p[0], p[1], zu + 0.4)), (du, dw)
    # hole along -n through the origin, right through to the top face
    for s_ in (0.5, 1.5, 2.5):
        assert not inside(shape, o - s_ * n)
        assert inside(shape, o - s_ * n + 1.6 * u) and inside(shape, o - s_ * n + 1.6 * w)     # d = 2.6 -> r = 1.3
        assert not inside(shape, o - s_ * n + 1.0 * u)
    info = [r for r in rep if r["feature"] == "seats"][0]["seats"][0]
    assert info["hole_from"] == "origin" and info["hole_offset"] == pytest.approx(0.0, abs=1e-9)
    assert info["pocket_depth"] > 1.0 and info["hole_length"] > 4.0


def test_seat_hole_key_moves_the_hole_axis():
    x, y = 42.0, -20.0
    shift = 5.0
    seat = seat_at(x, y, hole_shift=shift, length=26.0, skew=math.radians(-3.0))
    shape, rep = B.build_part_with_report(make_hub(under=True, seats=[seat]))
    assert B.is_valid(shape) and len(B.solids_of(shape)) == 1
    o, n, u = (np.array(seat[k]) for k in ("origin", "n", "u"))
    hc = o + shift * u
    for s_ in (0.5, 1.5, 2.5):
        assert not inside(shape, hc - s_ * n)                 # the hole is on the axis through "hole"
        assert inside(shape, o - s_ * n)                      # ... and no longer through the origin
        assert inside(shape, hc - s_ * n + 1.6 * u)
    info = [r for r in rep if r["feature"] == "seats"][0]["seats"][0]
    assert info["hole_from"] == "hole" and info["hole_offset"] == pytest.approx(shift, abs=1e-6)
    assert np.array(info["hole_centre"]) == pytest.approx(hc, abs=1e-6)
    # without the key the same seat drills through the origin
    seat0 = {k: v for k, v in seat.items() if k != "hole"}
    shape0 = B.build_hub(make_hub(under=True, seats=[seat0]))
    assert not inside(shape0, o - 1.5 * n) and inside(shape0, hc - 1.5 * n)
    assert B.volume_mm3(shape0) == pytest.approx(B.volume_mm3(shape), rel=2e-3)


def test_many_seats_one_solid():
    seats = [seat_at(sx * 42.0, y, name=f"Arm_{i}_{'L' if sx < 0 else 'R'}", hole_shift=4.0 * sx,
                     skew=math.radians(4.0 * sx))
             for i, y in enumerate((-36.0, -12.0, 12.0, 36.0)) for sx in (-1, 1)]
    shape, rep = B.build_part_with_report(make_hub(under=True, seats=seats))
    assert B.is_valid(shape) and len(B.solids_of(shape)) == 1
    srep = [r for r in rep if r["feature"] == "seats"][0]
    assert len(srep["seats"]) == 8 and srep["copies"] == 16
    assert abs(srep["check_error"]) < 0.5
    for seat in seats:
        o, n, u = np.array(seat["origin"]), np.array(seat["n"]), np.array(seat["u"])
        sx = 1.0 if o[0] > 0 else -1.0
        assert not inside(shape, o + 0.2 * n)                       # pocket
        assert inside(shape, o - 0.2 * n - 2.5 * sx * u)            # landing floor, away from the hole
        assert not inside(shape, o - 0.5 * n + 4.0 * sx * u)        # the hole, 4 mm along u


def test_synthetic_hub_with_arcs_spline_and_windows():
    spec = S.synth_hub()
    shape, rep = B.build_part_with_report(spec)
    assert B.is_valid(shape) and len(B.solids_of(shape)) == 1
    info = rep[0]
    assert info["top_dev"] <= 0.15 and info["under_from"] == "thickness"
    region = B._hub_region(spec["hub"])
    assert 0.85 * region.area * 5.0 < B.volume_mm3(shape) < region.area * 5.0
    assert not inside(shape, (42.0, 20.0, float(S.hub_height(42.0, 20.0)) - 2.5))      # round window
    assert not inside(shape, (0.0, 46.0, float(S.hub_height(0.0, 46.0)) - 2.5))        # slot window
    seat = spec["hub"]["seats"][2]
    assert "hole" in seat
    srep = [r for r in rep if r["feature"] == "seats"][0]["seats"][2]
    assert srep["hole_from"] == "hole" and srep["hole_offset"] == pytest.approx(3.0, abs=1e-6)


def test_noisy_grid_is_smoothed_not_followed():
    spec = S.synth_hub(noise=0.02)
    top, under, info = B.hub_surfaces(spec)
    assert info["top_dev"] <= 0.15
    assert info["top_knot_spacing"] > 2.5 * 1.05            # a least-squares fit, not the interpolant
    assert B.is_valid(B.build_hub(spec))


def test_hub_errors():
    spec = make_hub(under=True)
    bad = copy.deepcopy(spec)
    bad["hub"]["under_z"] = (np.array(bad["hub"]["top_z"]) + 1.0).tolist()            # underside above the top
    with pytest.raises(B.CadBuildError) as e:
        B.build_hub(bad)
    assert e.value.part == "Hub" and "underside" in str(e.value)
    bad = copy.deepcopy(spec)
    bad["hub"]["under_z"] = bad["hub"]["under_z"][:-1]
    with pytest.raises(B.CadBuildError):
        B.build_hub(bad)
    bad = copy.deepcopy(spec)
    bad["hub"]["top_z"][3][3] = float("nan")
    with pytest.raises(B.CadBuildError):
        B.build_hub(bad)
    bad_seat = seat_at(-42, 0)
    bad = make_hub(under=True, seats=[dict(bad_seat, u=bad_seat["n"])])                  # u parallel to n
    with pytest.raises(B.CadBuildError) as e:
        B.build_hub(bad)
    assert "seat" in (e.value.feature or "")
    with pytest.raises(B.CadBuildError):
        B.build_hub({"name": "H", "kind": "hub"})


def test_seat_outside_the_hub_is_reported():
    seat = seat_at(-42.0, 0.0)
    seat["origin"][2] -= 30.0                                 # landing far below the hub, toward the head
    shape, rep = B.build_part_with_report(make_hub(under=True, seats=[seat]))
    assert B.is_valid(shape)
    assert any("no pocket cut" in w for w in B.report_warnings(rep))
