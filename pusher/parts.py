"""PartSpecs for the cup, dummy puck, stiffness coupon and hub."""
from __future__ import annotations
import math
import numpy as np
from .arms import poly_loop, _r
from .layout import HubGeom, _poly_to_loop


def _arc_pt(r, deg):
    a = np.radians(deg)
    return [round(r * np.cos(a), 4), round(r * np.sin(a), 4)]


def cup_dims(g: dict, d_back: float = 22.5) -> dict:
    Ri = (d_back + g["cup_fit"]) / 2
    Ro = Ri + g["cup_wall"]
    pin_min = g["eye_h"] / 2 + 0.5
    return dict(Ri=Ri, Ro=Ro, pin_min=pin_min, blade_h=pin_min + g["click_range"] + 3.6)


def cup_spec(g: dict, name: str, slot_range: int, ridge_side: int, placement: dict, d_back: float = 22.5) -> dict:
    """Cup in cup-local coords: origin = centre of the cartridge-back contact face, +Z toward the head,
    +X toward the arm root (C opening / wire exit), blades at +-Y rising toward the shell (-Z)."""
    dm = cup_dims(g, d_back)
    Ri, Ro, pin_min = dm["Ri"], dm["Ro"], dm["pin_min"]
    ft, W, bt, bw = g["floor_t"], g["arm_w"], g["blade_t"], g["blade_w"]
    rng = int(g["click_range"])
    slot_range = int(max(0, min(rng, slot_range)))
    rh, rw = g["ridge_h"], g["ridge_w"]
    feats = []
    feats.append(dict(name="Floor", op="add", type="extrude", plane="XY", offset=-ft, depth=ft,
                      profile=dict(outer={"circle": {"c": [0, 0], "r": round(Ro, 4)}}, holes=[])))
    half = g["cup_open_deg"] / 2
    wall = {"start": _arc_pt(Ro, half), "segs": [
        {"type": "arc", "via": _arc_pt(Ro, 180), "to": _arc_pt(Ro, -half)},
        {"type": "line", "to": _arc_pt(Ri, -half)},
        {"type": "arc", "via": _arc_pt(Ri, 180), "to": _arc_pt(Ri, half)},
        {"type": "line", "to": _arc_pt(Ro, half)}]}
    feats.append(dict(name="CWall", op="add", type="extrude", plane="XY", offset=0.0, depth=g["cup_wall_h"],
                      profile=dict(outer=wall, holes=[])))
    sw = g["wire_slot_w"]
    feats.append(dict(name="WireSlot", op="cut", type="extrude", plane="XY", offset=-ft - 0.5, depth=ft + 1.0,
                      profile=dict(outer=poly_loop([[-sw / 2, -sw / 2], [Ro + 2, -sw / 2], [Ro + 2, sw / 2], [-sw / 2, sw / 2]]), holes=[])))
    # blades (plane XZ: sketch (x, z), extrude +Y)
    H = dm["blade_h"]
    z_top = -ft - H                      # far end (toward the shell)
    zs0 = -ft - pin_min                  # pin centre at click 0
    zs1 = zs0 - slot_range               # pin centre at the last click (hard stop)
    r = g["screw_clear_d"] / 2
    # blade profile, rooted 1 mm into the floor
    blade = poly_loop([[-bw / 2, -ft + 1.0], [bw / 2, -ft + 1.0], [bw / 2, z_top + 1.5], [bw / 2 - 1.5, z_top],
                       [-bw / 2 + 1.5, z_top], [-bw / 2, z_top + 1.5]])
    if slot_range > 0:
        slot = {"start": [r, zs0], "segs": [{"type": "line", "to": [r, zs1]},
                                            {"type": "arc", "via": [0, round(zs1 - r, 4)], "to": [-r, zs1]},
                                            {"type": "line", "to": [-r, zs0]},
                                            {"type": "arc", "via": [0, round(zs0 + r, 4)], "to": [r, zs0]}]}
    else:
        slot = {"circle": {"c": [0, zs0], "r": r}}
    gapA = (rh + 0.15) if rng > 0 else 0.25            # ridge side: ridges overlap 0.25 mm loose, so sliding clicks
    gapB = 0.25
    yA0 = W / 2 + gapA                  # inner face of the ridge-side blade (at +Y*ridge_side)
    yB0 = W / 2 + gapB
    if ridge_side > 0:
        offA, offB = yA0, -(yB0 + bt)
        ridge_off = yA0 - rh
        tickA_off, tickB_off = yA0 + bt - 0.3, -(yB0 + bt)
    else:
        offA, offB = -(yA0 + bt), yB0
        ridge_off = -yA0
        tickA_off, tickB_off = -(yA0 + bt), yB0 + bt - 0.3
    feats.append(dict(name="BladeA", op="add", type="extrude", plane="XZ", offset=offA, depth=bt,
                      profile=dict(outer=blade, holes=[slot])))
    feats.append(dict(name="BladeB", op="add", type="extrude", plane="XZ", offset=offB, depth=bt,
                      profile=dict(outer=blade, holes=[slot])))
    if rng > 0 and rh > 0:
        # ridges on the inner face of blade A, either side of the slot, half a pitch off the arm's ridges
        n = slot_range + int(g["eye_h"])
        z0 = zs0 + (int(g["eye_h"]) / 2 - 0.5)
        for k, (xa, xb) in enumerate(((-bw / 2, -r - 0.3), (r + 0.3, bw / 2))):
            feats.append(dict(name=f"ClickRidges{k + 1}", op="add", type="extrude", plane="XZ", offset=ridge_off - (0.05 if ridge_side < 0 else 0.0),
                              depth=rh + 0.05,
                              profile=dict(outer=poly_loop([[xa, z0 - rw / 2], [xb, z0 - rw / 2], [xb, z0 + rw / 2], [xa, z0 + rw / 2]]), holes=[]),
                              pattern=dict(dir=[0, 0, -1.0], count=n)))
    if slot_range > 0:
        # scale ticks beside the slot on both outer faces: the screw centre is the pointer
        for nm, off in (("ScaleA", tickA_off), ("ScaleB", tickB_off)):
            feats.append(dict(name=nm, op="cut", type="extrude", plane="XZ", offset=off, depth=0.3,
                              profile=dict(outer=poly_loop([[r + 0.5, zs0 - 0.15], [r + 2.2, zs0 - 0.15], [r + 2.2, zs0 + 0.15], [r + 0.5, zs0 + 0.15]]), holes=[]),
                              pattern=dict(dir=[0, 0, -1.0], count=slot_range + 1)))
            feats.append(dict(name=nm + "_5", op="cut", type="extrude", plane="XZ", offset=off, depth=0.3,
                              profile=dict(outer=poly_loop([[-bw / 2 + 0.6, zs0 - 0.15], [-r - 0.5, zs0 - 0.15], [-r - 0.5, zs0 + 0.15], [-bw / 2 + 0.6, zs0 + 0.15]]), holes=[]),
                              pattern=dict(dir=[0, 0, -5.0], count=slot_range // 5 + 1)))
    return dict(name=name, kind="cup", role="rigid", placement=placement, features=feats,
                print=dict(up=[0, -float(ridge_side), 0],
                           notes="Print with the ridged blade's outer face on the bed (ridges face up); "
                                 "turn supports on for the other blade and the wall."),
                meta=dict(slot_range=slot_range, ridge_side=ridge_side, blade_h=round(H, 2), outer_d=round(2 * Ro, 2)))


def puck_spec(name: str, placement: dict, d: float = 22.5, length: float = 24.0) -> dict:
    """Dummy 'electrode' for the mirrored side: a domed cylinder that sits in the cup (same local frame as the cup)."""
    r = d / 2
    # dome: circular arc centred on the axis, from the cylinder edge to the apex
    hd = (r * r + 36.0) / 12.0
    zc = length - hd
    th = 0.5 * math.asin(min(1.0, r / hd))
    via = [round(hd * math.sin(th), 4), round(zc + hd * math.cos(th), 4)]
    prof = {"start": [0, 0], "segs": [{"type": "line", "to": [r, 0]}, {"type": "line", "to": [r, length - 6.0]},
                                      {"type": "arc", "via": via, "to": [0, length]},
                                      {"type": "line", "to": [0, 0]}]}
    feats = [dict(name="Body", op="add", type="revolve", plane="XZ", profile=dict(outer=prof, holes=[]), axis=[[0, 0], [0, 1]])]
    return dict(name=name, kind="puck", role="flex", placement=placement, features=feats,
                print=dict(up=[0, 0, 1], notes="Print flat end down."), meta={})


def coupon_spec(g: dict, t: float, name: str = "Coupon") -> dict:
    """Straight calibration strip: clamp the 30 mm tab, hang a weight from the tip hole, measure the drop."""
    W, L = g["arm_w"], g["coupon_free_len"]
    tab = 30.0
    feats = [
        dict(name="Strip", op="add", type="extrude", plane="XY", offset=-W / 2, depth=W,
             profile=dict(outer=poly_loop([[-tab, -t / 2], [L + 6, -t / 2], [L + 6, t / 2], [-tab, t / 2]]), holes=[])),
        dict(name="ClampTab", op="add", type="extrude", plane="XY", offset=-W / 2, depth=W,
             profile=dict(outer=poly_loop([[-tab, -3.0], [0, -3.0], [0, 3.0], [-tab, 3.0]]), holes=[])),
        dict(name="WeightHole", op="cut", type="revolve", plane="XY",
             profile=dict(outer=poly_loop([[L, -t], [L + 1.2, -t], [L + 1.2, t], [L, t]]), holes=[]), axis=[[L, -t - 1], [L, t + 1]]),
        dict(name="ClampLine", op="cut", type="extrude", plane="XY", offset=W / 2 - 0.3, depth=0.4,
             profile=dict(outer=poly_loop([[-0.2, -3.0], [0.2, -3.0], [0.2, 3.0], [-0.2, 3.0]]), holes=[])),
    ]
    return dict(name=name, kind="coupon", role="flex",
                placement=dict(origin=[150.0, -60.0, 0.0], x=[1, 0, 0], y=[0, 1, 0], z=[0, 0, 1]), features=feats,
                print=dict(up=[0, 0, 1], notes="Print on its side exactly like the arms (same filament, same settings)."),
                meta=dict(free_length=L, thickness=t, width=W))


def hub_spec(hub: HubGeom, g: dict, outline_poly, seats: list) -> dict:
    """seats: list of dicts(name, origin, u, n, hole) in WORLD coords (origin = pocket-floor point under the screw)."""
    Lf, W = g["foot_len"], g["arm_w"]
    ext = 10.0                                  # pocket runs past the foot on the arm's exit side
    out = []
    for s in seats:
        u, n = np.asarray(s["u"], float), np.asarray(s["n"], float)
        w = np.cross(u, n)
        centre = np.asarray(s["origin"], float) + u * (ext / 2)
        out.append(dict(name=s["name"], origin=hub.to_local(centre).round(4).tolist(), u=hub.vec_local(u).round(6).tolist(),
                        n=hub.vec_local(n).round(6).tolist(), w=hub.vec_local(w).round(6).tolist(),
                        length=round(Lf + 0.5 + ext, 3), width=round(W + 0.5, 3), hole_d=g["pin_tap_d"],
                        hole=hub.to_local(s["origin"]).round(4).tolist()))
    # export only the part of the height grid that the outline needs (the full grid runs into the steep side walls)
    x0, y0, x1, y1 = outline_poly.bounds
    ix = np.nonzero((hub.gx >= x0 - 7.0) & (hub.gx <= x1 + 7.0))[0]
    iy = np.nonzero((hub.gy >= y0 - 7.0) & (hub.gy <= y1 + 7.0))[0]
    gx, gy, top, under = hub.gx[ix], hub.gy[iy], hub.top[np.ix_(iy, ix)], hub.under[np.ix_(iy, ix)]
    return dict(
        name="Hub", kind="hub", role="rigid",
        placement=dict(origin=hub.origin.round(4).tolist(), x=hub.x.round(6).tolist(), y=hub.y.round(6).tolist(), z=hub.z.round(6).tolist()),
        features=[],
        hub=dict(grid_x=gx.round(4).tolist(), grid_y=gy.round(4).tolist(), top_z=np.round(top, 4).tolist(), under_z=np.round(under, 4).tolist(),
                 thickness=g["hub_t"], outline=dict(outer=_poly_to_loop(outline_poly), holes=[]), windows=[], seats=out),
        print=dict(up=[0, 0, -1], notes="Print with the curved top (glue face) up on supports, or underside up; rigid filament."),
        meta=dict(seats=[s["name"] for s in seats]),
    )
