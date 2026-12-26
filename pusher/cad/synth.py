"""Synthetic PartSpecs shaped like the real parts (docs/SPEC.md section 1).

Used by tests/test_cad_*.py and for timing the CAD back-end before pusher/design.py exists.
Everything here is plain JSON-able dicts following SPEC section 3. ``meta`` carries the analytic
data the tests use for independent volume estimates.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


# ----------------------------------------------------------------------------------------------
# loop helpers
# ----------------------------------------------------------------------------------------------
def poly_loop(pts: Sequence[Sequence[float]]) -> Dict[str, Any]:
    pts = [[float(a), float(b)] for a, b in pts]
    return {"start": pts[0], "segs": [{"type": "line", "to": p} for p in pts[1:] + [pts[0]]]}


def rect_loop(a0: float, b0: float, a1: float, b1: float) -> Dict[str, Any]:
    return poly_loop([(a0, b0), (a1, b0), (a1, b1), (a0, b1)])


def circle_loop(c: Sequence[float], r: float) -> Dict[str, Any]:
    return {"circle": {"c": [float(c[0]), float(c[1])], "r": float(r)}}


def stadium_loop(c0: Sequence[float], c1: Sequence[float], r: float) -> Dict[str, Any]:
    """Slot with semicircular ends of radius r around the segment c0 -> c1 (lines + three-point arcs)."""
    c0, c1 = np.asarray(c0, float), np.asarray(c1, float)
    t = (c1 - c0) / np.linalg.norm(c1 - c0)
    n = np.array([-t[1], t[0]])
    p = lambda v: [float(v[0]), float(v[1])]
    return {
        "start": p(c0 - n * r),
        "segs": [
            {"type": "line", "to": p(c1 - n * r)},
            {"type": "arc", "via": p(c1 + t * r), "to": p(c1 + n * r)},
            {"type": "line", "to": p(c0 + n * r)},
            {"type": "arc", "via": p(c0 - t * r), "to": p(c0 - n * r)},
        ],
    }


def placement(origin=(0, 0, 0), yaw=0.0, pitch=0.0, roll=0.0) -> Dict[str, Any]:
    """Orthonormal right-handed frame from Z-Y-X Euler angles (degrees)."""
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    r = rz @ ry @ rx
    return {"origin": [float(c) for c in origin], "x": r[:, 0].tolist(), "y": r[:, 1].tolist(), "z": r[:, 2].tolist()}


# ----------------------------------------------------------------------------------------------
# arm
# ----------------------------------------------------------------------------------------------
def _centreline(length: float, bend: float, n: int, bow: bool):
    """Dense centre line (n points): position, unit tangent, unit left normal, arc length."""
    s = np.linspace(0.0, length, n)
    q = s / length
    if bow:
        theta = bend * np.sin(math.pi * (1 - 2 * q) / 2.0)     # symmetric arch: +bend ... -bend
    else:
        theta = bend * (0.75 * q + 0.25 * q * q)
    ds = np.diff(s)
    tx, ty = np.cos(theta), np.sin(theta)
    x = np.concatenate(([0.0], np.cumsum(0.5 * (tx[1:] + tx[:-1]) * ds)))
    y = np.concatenate(([0.0], np.cumsum(0.5 * (ty[1:] + ty[:-1]) * ds)))
    c = np.column_stack([x, y])
    t = np.column_stack([tx, ty])
    nrm = np.column_stack([-ty, tx])
    return s, c, t, nrm


def synth_arm(
    name: str = "Arm_GND",
    length: float = 110.0,
    bend: float = 1.1,
    t_root: float = 2.4,
    t_tip: float = 1.6,
    width: float = 12.0,
    n_fit: int = 30,
    bow: bool = False,
    groove_overshoot: float = 0.3,
    place: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Curved compliant arm (SPEC 3.4): planar profile in local XY, extruded mid-plane across the width (Z).

    Features: Band (two ~n_fit point spline sides + two lines), Foot block(s), Eye block with a through
    hole, FootScrew revolve-cut with its axis in the sketch plane (counterbored), WireGroove mid-plane cut
    along the outer face, and patterned click Ridges on the eye block."""
    dense = 4001
    s, c, t, nrm = _centreline(length, bend, dense, bow)
    thick = t_root + (t_tip - t_root) * (s / length)
    if bow:
        thick = t_root + (t_tip - t_root) * np.sin(math.pi * s / length)
    outer = c + nrm * (thick / 2)[:, None]
    inner = c - nrm * (thick / 2)[:, None]
    idx = np.round(np.linspace(0, dense - 1, n_fit)).astype(int)
    fo, fi = outer[idx], inner[idx]
    p = lambda v: [float(v[0]), float(v[1])]

    band = {
        "start": p(fo[0]),
        "segs": [
            {"type": "spline", "pts": [p(v) for v in fo[1:]]},
            {"type": "line", "to": p(fi[-1])},
            {"type": "spline", "pts": [p(v) for v in fi[-2::-1]]},
            {"type": "line", "to": p(fo[0])},
        ],
    }
    half = width / 2
    feats: List[Dict[str, Any]] = [
        {"name": "Band", "op": "add", "type": "extrude", "plane": "XY", "offset": -half, "depth": width,
         "profile": {"outer": band, "holes": []}}
    ]
    polys: Dict[str, Any] = {"band": np.vstack([outer, inner[::-1]]).tolist()}

    def block(centre, tang, norm, a0, a1, b0, b1):
        """Rectangle in the (tang, norm) frame at centre."""
        return [p(centre + tang * a + norm * b) for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]

    # --- feet: mounting face on the inner (-normal) side
    foot_ends = [0] + ([dense - 1] if bow else [])
    screws = []
    for k, i in enumerate(foot_ends):
        sign = 1.0 if i == 0 else -1.0
        tang, norm = t[i] * sign, nrm[i]
        fpts = block(c[i], tang, norm, -2.0, 14.0, -4.0, 3.0)
        feats.append({"name": f"Foot{k}", "op": "add", "type": "extrude", "plane": "XY", "offset": -half,
                      "depth": width, "profile": {"outer": poly_loop(fpts), "holes": []}})
        polys[f"foot{k}"] = fpts
        # counterbored screw hole: axis along the foot normal, in the sketch plane
        ax0 = c[i] + tang * 6.0 + norm * (-5.0)
        ax1 = c[i] + tang * 6.0 + norm * 4.0
        a = c[i] + tang * 6.0
        prof = [a + norm * -5.0, a + tang * 1.7 + norm * -5.0, a + tang * 1.7 + norm * 0.5,
                a + tang * 2.9 + norm * 0.5, a + tang * 2.9 + norm * 4.0, a + norm * 4.0]
        screws.append({"name": f"FootScrew{k}", "op": "cut", "type": "revolve", "plane": "XY",
                       "profile": {"outer": poly_loop([p(v) for v in prof]), "holes": []},
                       "axis": [p(ax0), p(ax1)]})
    # material removed by one screw hole inside the foot block (block spans norm -4 .. 3)
    screw_volume = math.pi * (1.7 ** 2 * 4.5 + 2.9 ** 2 * 2.5)

    # --- eye block (tip for a cantilever, middle for a bow) with a through hole across the width
    ie = dense - 1 if not bow else dense // 2
    tang, norm = t[ie], nrm[ie]
    if bow:
        epts = block(c[ie], tang, norm, -6.0, 6.0, -9.0, 0.5)
        hole_c = c[ie] + norm * -5.5
        ridge_base, ridge_dir, ridge_out = c[ie] + tang * -2.5 + norm * -9.0, tang, -norm
    else:
        epts = block(c[ie], tang, norm, -3.0, 9.0, -4.0, 4.0)
        hole_c = c[ie] + tang * 4.5
        ridge_base, ridge_dir, ridge_out = c[ie] + tang * 1.0 + norm * -4.0, tang, -norm
    hole_r = 1.6
    feats.append({"name": "Eye", "op": "add", "type": "extrude", "plane": "XY", "offset": -half, "depth": width,
                  "profile": {"outer": poly_loop(epts), "holes": [circle_loop(hole_c, hole_r)]}})
    polys["eye"] = epts
    feats += screws

    # --- wire groove: mid-plane cut along the outer (shell-side) face
    g_w, g_d = 3.0, 0.8
    lo, hi = (16.0, length - 6.0) if not bow else (16.0, length - 16.0)
    gi = np.nonzero((s >= lo) & (s <= hi))[0]
    gidx = gi[np.round(np.linspace(0, len(gi) - 1, n_fit)).astype(int)]
    g_out = c + nrm * (thick / 2 + groove_overshoot)[:, None]
    g_in = c + nrm * (thick / 2 - g_d)[:, None]
    groove = {
        "start": p(g_out[gidx[0]]),
        "segs": [
            {"type": "spline", "pts": [p(v) for v in g_out[gidx[1:]]]},
            {"type": "line", "to": p(g_in[gidx[-1]])},
            {"type": "spline", "pts": [p(v) for v in g_in[gidx[-2::-1]]]},
            {"type": "line", "to": p(g_out[gidx[0]])},
        ],
    }
    feats.append({"name": "WireGroove", "op": "cut", "type": "extrude", "plane": "XY", "offset": -g_w / 2,
                  "depth": g_w, "profile": {"outer": groove, "holes": []}})
    polys["groove"] = np.vstack([g_out[gi[0]:gi[-1] + 1], g_in[gi[0]:gi[-1] + 1][::-1]]).tolist()

    # --- click ridges: 1 mm pitch triangular ridges on the eye block face
    n_ridge = 6
    tri = [ridge_base + ridge_dir * -0.4 + ridge_out * -0.2, ridge_base + ridge_dir * 0.4 + ridge_out * -0.2,
           ridge_base + ridge_out * 0.45]
    feats.append({"name": "Ridges", "op": "add", "type": "extrude", "plane": "XY", "offset": -half, "depth": width,
                  "profile": {"outer": poly_loop([p(v) for v in tri]), "holes": []},
                  "pattern": {"dir": [float(ridge_dir[0]), float(ridge_dir[1]), 0.0], "count": n_ridge}})
    polys["ridges"] = [[p(v + ridge_dir * k) for v in tri] for k in range(n_ridge)]

    return {
        "name": name,
        "kind": "arm",
        "role": "flex",
        "placement": place or placement(),
        "features": feats,
        "print": {"up": [0.0, 0.0, 1.0], "notes": "on its side, print lines along the arm"},
        "meta": {
            "width": width,
            "polys": polys,
            "eye_hole": {"c": p(hole_c), "r": hole_r},
            "groove": {"w": g_w, "d": g_d, "overshoot": groove_overshoot},
            "screw_volume": screw_volume,
            "n_feet": len(foot_ends),
            "centreline": c[::40].tolist(),
        },
    }


# ----------------------------------------------------------------------------------------------
# cup
# ----------------------------------------------------------------------------------------------
def synth_cup(name: str = "Cup_GND", r_out: float = 14.5, r_in: float = 11.5, wall_h: float = 8.0,
              n_ticks: int = 8, place: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Rigid cup: floor disc, C-shaped wall (arc segments), two slotted blades behind the floor (they
    straddle the arm's eye block), a wire slot through the floor and patterned scale ticks."""
    floor_t = 2.0
    a0, a1 = math.radians(35.0), math.radians(325.0)
    pt = lambda r, a: [r * math.cos(a), r * math.sin(a)]
    c_wall = {
        "start": pt(r_out, a0),
        "segs": [
            {"type": "arc", "via": pt(r_out, math.pi), "to": pt(r_out, a1)},
            {"type": "line", "to": pt(r_in, a1)},
            {"type": "arc", "via": pt(r_in, math.pi), "to": pt(r_in, a0)},
            {"type": "line", "to": pt(r_out, a0)},
        ],
    }
    blade_h, blade_t, gap = 24.0, 2.5, 6.0          # blades at |y| in [gap, gap + blade_t], z in [-blade_h, 0]
    slot = stadium_loop((0.0, -18.3), (0.0, -7.7), 1.7)
    blade = {"outer": rect_loop(-6.0, -blade_h, 6.0, 0.0), "holes": [slot]}
    slot_area = 2 * 1.7 * 10.6 + math.pi * 1.7 ** 2
    tick = rect_loop(3.5, -20.2, 6.5, -19.8)        # overshoots the blade edge (x = 6) by 0.5
    tick_depth_in = 0.4
    feats = [
        {"name": "Floor", "op": "add", "type": "extrude", "plane": "XY", "offset": 0.0, "depth": floor_t,
         "profile": {"outer": circle_loop((0, 0), r_out), "holes": []}},
        {"name": "Wall", "op": "add", "type": "extrude", "plane": "XY", "offset": floor_t, "depth": wall_h,
         "profile": {"outer": c_wall, "holes": []}},
        {"name": "BladeA", "op": "add", "type": "extrude", "plane": "XZ", "offset": gap, "depth": blade_t,
         "profile": blade},
        {"name": "BladeB", "op": "add", "type": "extrude", "plane": "XZ", "offset": -gap - blade_t, "depth": blade_t,
         "profile": blade},
        {"name": "WireSlot", "op": "cut", "type": "extrude", "plane": "XY", "offset": -0.5, "depth": floor_t + 1.0,
         "profile": {"outer": rect_loop(0.0, -1.5, r_out + 2.0, 1.5), "holes": []}},
        {"name": "Ticks", "op": "cut", "type": "extrude", "plane": "XZ", "offset": gap + blade_t - tick_depth_in,
         "depth": tick_depth_in + 0.4, "profile": {"outer": tick, "holes": []},
         "pattern": {"dir": [0.0, 0.0, 2.0], "count": n_ticks}},
    ]
    # exact volume
    wall_v = (a1 - a0) / 2.0 * (r_out ** 2 - r_in ** 2) * wall_h
    floor_v = math.pi * r_out ** 2 * floor_t
    blade_v = (12.0 * blade_h - slot_area) * blade_t
    # wire slot through the floor: |y| <= 1.5, x >= 0, inside the disc
    h = 1.5
    seg = r_out ** 2 * math.asin(h / r_out) + h * math.sqrt(r_out ** 2 - h ** 2)   # area of |y|<=h strip, x>=0 half
    slot_v = seg * floor_t
    tick_v = n_ticks * (6.0 - 3.5) * 0.4 * tick_depth_in
    return {
        "name": name,
        "kind": "cup",
        "role": "rigid",
        "placement": place or placement(),
        "features": feats,
        "print": {"up": [0.0, 0.0, -1.0], "notes": "wall rim on the bed"},
        "meta": {
            "volume": floor_v + wall_v + 2 * blade_v - slot_v - tick_v,
            "parts": {"floor": floor_v, "wall": wall_v, "blade": blade_v, "slot": slot_v, "ticks": tick_v},
            "r_out": r_out, "r_in": r_in, "floor_t": floor_t, "wall_h": wall_h,
            "blade": {"gap": gap, "t": blade_t, "h": blade_h},
        },
    }


# ----------------------------------------------------------------------------------------------
# puck / coupon
# ----------------------------------------------------------------------------------------------
def synth_puck(name: str = "Puck", place: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Flanged bushing made with a revolve-add (axis = local Z, sketched on XZ) plus a cross hole."""
    prof = poly_loop([(2.0, 0.0), (9.0, 0.0), (9.0, 2.0), (5.0, 2.0), (5.0, 8.0), (2.0, 8.0)])
    vol = math.pi * ((9 ** 2 - 2 ** 2) * 2.0 + (5 ** 2 - 2 ** 2) * 6.0)
    feats = [
        {"name": "Body", "op": "add", "type": "revolve", "plane": "XZ", "profile": {"outer": prof, "holes": []},
         "axis": [[0.0, 0.0], [0.0, 1.0]]},
        {"name": "Flat", "op": "cut", "type": "extrude", "plane": "YZ", "offset": 7.0, "depth": 3.0,
         "profile": {"outer": rect_loop(-10.0, -1.0, 10.0, 3.0), "holes": []}},
    ]
    return {"name": name, "kind": "puck", "role": "rigid", "placement": place or placement(), "features": feats,
            "print": {"up": [0.0, 0.0, 1.0], "notes": ""}, "meta": {"volume_before_flat": vol}}


def synth_coupon(name: str = "Coupon", length: float = 80.0, t: float = 2.0, width: float = 12.0,
                 place: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    feats = [
        {"name": "Strip", "op": "add", "type": "extrude", "plane": "XY", "offset": -width / 2, "depth": width,
         "profile": {"outer": rect_loop(0.0, -t / 2, length, t / 2), "holes": []}},
        {"name": "Clamp", "op": "add", "type": "extrude", "plane": "XY", "offset": -width / 2, "depth": width,
         "profile": {"outer": rect_loop(-20.0, -4.0, 0.0, 4.0), "holes": [circle_loop((-10.0, 0.0), 1.7)]}},
    ]
    vol = (length * t + 20.0 * 8.0 - math.pi * 1.7 ** 2) * width
    return {"name": name, "kind": "coupon", "role": "flex", "placement": place or placement(), "features": feats,
            "print": {"up": [0.0, 0.0, 1.0], "notes": ""}, "meta": {"volume": vol}}


# ----------------------------------------------------------------------------------------------
# hub
# ----------------------------------------------------------------------------------------------
HUB_ELLIPSOID = (100.0, 115.0, 85.0)


def hub_height(x, y, abc=HUB_ELLIPSOID):
    a, b, c = abc
    x, y = np.asarray(x, float), np.asarray(y, float)
    return c * np.sqrt(np.clip(1.0 - (x / a) ** 2 - (y / b) ** 2, 1e-9, None)) - c


def hub_normal(x: float, y: float, abc=HUB_ELLIPSOID) -> np.ndarray:
    """Unit normal of the height surface pointing to +Z (toward the shell)."""
    a, b, c = abc
    w = math.sqrt(1.0 - (x / a) ** 2 - (y / b) ** 2)
    n = np.array([c * x / (a * a * w), c * y / (b * b * w), 1.0])
    return n / np.linalg.norm(n)


def synth_hub(name: str = "Hub", step: float = 2.5, thickness: float = 5.0, noise: float = 0.0, seed: int = 1,
              place: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """U-shaped hub under an ellipsoid-cap roof: outline with lines, arcs and a spline edge, two windows
    (slot + circle) and three seats at different tilts (aligned with the surface, straight down, skewed).
    The third seat has an off-centre "hole" point."""
    gx = np.arange(-62.5, 62.5 + 1e-9, step)
    gy = np.arange(-72.5, 72.5 + 1e-9, step)
    xx, yy = np.meshgrid(gx, gy)
    zz = hub_height(xx, yy)
    if noise > 0:
        zz = zz + np.random.default_rng(seed).normal(0.0, noise, zz.shape)
    k = 8.0 * math.sqrt(0.5)
    outline = {
        "start": [-47.0, -65.0],
        "segs": [
            {"type": "line", "to": [-30.0, -65.0]},
            {"type": "line", "to": [-30.0, -5.0]},
            {"type": "arc", "via": [0.0, 25.0], "to": [30.0, -5.0]},
            {"type": "line", "to": [30.0, -65.0]},
            {"type": "line", "to": [47.0, -65.0]},
            {"type": "arc", "via": [47.0 + k, -57.0 - k], "to": [55.0, -57.0]},
            {"type": "line", "to": [55.0, 57.0]},
            {"type": "arc", "via": [47.0 + k, 57.0 + k], "to": [47.0, 65.0]},
            {"type": "spline", "pts": [[20.0, 68.0], [0.0, 69.0], [-20.0, 68.0], [-47.0, 65.0]]},
            {"type": "arc", "via": [-47.0 - k, 57.0 + k], "to": [-55.0, 57.0]},
            {"type": "line", "to": [-55.0, -57.0]},
            {"type": "arc", "via": [-47.0 - k, -57.0 - k], "to": [-47.0, -65.0]},
        ],
    }
    windows = [
        {"outer": stadium_loop((-12.0, 46.0), (12.0, 46.0), 6.0), "holes": []},
        {"outer": circle_loop((42.0, 20.0), 5.0), "holes": []},
    ]

    def seat(sname, x, y, n, u_hint, hole_shift=None, inset=3.0):
        n = np.asarray(n, float)
        n = n / np.linalg.norm(n)
        u = np.asarray(u_hint, float)
        u = u - (u @ n) * n
        u = u / np.linalg.norm(u)
        w = np.cross(n, u)
        o = np.array([x, y, float(hub_height(x, y)) - inset])
        d = {"name": sname, "origin": o.tolist(), "u": u.tolist(), "n": n.tolist(), "w": w.tolist(),
             "length": 16.0, "width": 12.0, "hole_d": 2.6}
        if hole_shift is not None:
            d["hole"] = (o + u * hole_shift).tolist()
        return d

    n1 = -hub_normal(-42.0, -30.0)                      # flush with the local surface
    n2 = np.array([0.0, 0.0, -1.0])                     # straight toward the head
    n3 = -hub_normal(-36.0, 46.0)
    ang = math.radians(20.0)                            # skewed 20 deg about local Y
    rot = np.array([[math.cos(ang), 0, math.sin(ang)], [0, 1, 0], [-math.sin(ang), 0, math.cos(ang)]])
    n3 = rot @ n3
    seats = [
        seat("Arm_O1", -42.0, -30.0, n1, (0, 1, 0)),
        seat("Arm_O2", 42.0, -30.0, n2, (0, 1, 0)),
        seat("Arm_Fz", -36.0, 46.0, n3, (1, 0, 0), hole_shift=-3.0),
    ]
    return {
        "name": name,
        "kind": "hub",
        "role": "rigid",
        "placement": place or placement(),
        "features": [],
        "hub": {
            "grid_x": gx.tolist(),
            "grid_y": gy.tolist(),
            "top_z": zz.tolist(),
            "thickness": thickness,
            "outline": {"outer": outline, "holes": []},
            "windows": windows,
            "seats": seats,
        },
        "print": {"up": [0.0, 0.0, 1.0], "notes": "roof face up, supports under the dome"},
        "meta": {"window_area": 2 * 6.0 * 24.0 + math.pi * 36.0 + math.pi * 25.0, "noise": noise},
    }


# ----------------------------------------------------------------------------------------------
# a full set, as in SPEC section 1: 8 arms, 8 cups, hub, puck, coupon
# ----------------------------------------------------------------------------------------------
def synth_set() -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = [synth_hub("Hub", place=placement((0, 10, 150)))]
    cant = ["Fz", "O1", "O2", "GND", "Dummy"]
    bows = ["Cz", "REF", "Pz"]
    for i, site in enumerate(cant):
        ang = 30.0 + 70.0 * i
        o = (60 * math.cos(math.radians(ang)), 10 + 70 * math.sin(math.radians(ang)), 120.0)
        specs.append(synth_arm(f"Arm_{site}", length=95.0 + 6 * i, bend=0.9 + 0.08 * i,
                               place=placement(o, yaw=ang, pitch=20.0, roll=90.0)))
        specs.append(synth_cup(f"Cup_{site}", r_out=14.5 + 0.1 * i,
                               place=placement((o[0] * 1.6, o[1] * 1.6, 70.0), yaw=ang, pitch=180.0 - 25.0)))
    for i, site in enumerate(bows):
        y = -40.0 + 45.0 * i
        specs.append(synth_arm(f"Arm_{site}", length=100.0 + 5 * i, bend=0.5 + 0.05 * i, bow=True,
                               place=placement((-45.0, y, 135.0), yaw=0.0, pitch=0.0, roll=-90.0)))
        specs.append(synth_cup(f"Cup_{site}", r_out=15.1 + 0.1 * i, place=placement((0.0, y, 100.0), pitch=180.0)))
    specs.append(synth_puck("Puck", place=placement((90, 0, 0))))
    specs.append(synth_coupon("Coupon", place=placement((0, -120, 0), roll=90.0)))
    return specs
