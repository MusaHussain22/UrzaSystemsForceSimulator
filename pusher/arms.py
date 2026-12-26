"""Arm geometry: centre-line in the arm plane, PartSpec features, and the beam-model input.

Construction coordinates (c-coords) for one arm: a 2D frame in the arm plane with origin at the free
position of the eye (pin) centre E, axis 0 along p (perpendicular to the electrode axis) and axis 1
along q = -axis (toward the shell).  The scalp pushes the eye along +q.
"""
from __future__ import annotations
import numpy as np
from scipy.interpolate import CubicSpline
from shapely.geometry import Point, Polygon
from .helmet import Helmet, _unit
from .layout import HubGeom, plane_basis, seat_frame


FOOT_GAP = 0.15      # the band leaves the foot this far below the seat plane, so it never rubs the hub


def rot2(v, ang):
    c, s = np.cos(ang), np.sin(ang)
    v = np.asarray(v, float)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def perp(v):
    return np.array([-v[1], v[0]])


def resample(pts, ds=1.0):
    pts = np.asarray(pts, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)]
    n = max(2, int(round(s[-1] / ds)) + 1)
    si = np.linspace(0, s[-1], n)
    return np.c_[np.interp(si, s, pts[:, 0]), np.interp(si, s, pts[:, 1])]


def spline_path(points, t0, t1, ds=1.0):
    """C2 path through points with unit end tangents t0, t1; returns ~ds-spaced polyline."""
    P = np.asarray(points, float)
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    u = np.r_[0, np.cumsum(d)]
    cs = CubicSpline(u, P, bc_type=((1, np.asarray(t0, float)), (1, np.asarray(t1, float))))
    dense = cs(np.linspace(0, u[-1], max(50, int(u[-1] * 8))))
    return resample(dense, ds)


def tangents(nodes):
    d = np.gradient(nodes, axis=0)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def arc_len(nodes):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))]


def thickness_profile(s, L, t, neck_len, neck_ratio):
    """Thickness along a band of length L ending at the eye block: constant t with a flexure neck near the end."""
    th = np.full_like(s, t, dtype=float)
    if neck_len > 0 and neck_ratio < 0.999 and L > neck_len + 12:
        tn = max(0.8, t * neck_ratio)
        ramp = 2.0
        a0, a1 = L - 1.5 - neck_len, L - 1.5          # neck plateau
        for i, si in enumerate(s):
            if a0 <= si <= a1:
                th[i] = tn
            elif a0 - ramp < si < a0:
                th[i] = tn + (t - tn) * 0.5 * (1 + np.cos(np.pi * (si - (a0 - ramp)) / ramp))
            elif a1 < si < a1 + ramp:
                th[i] = tn + (t - tn) * 0.5 * (1 - np.cos(np.pi * (si - a1) / ramp))
    return th


def _r(p):
    return [round(float(p[0]), 4), round(float(p[1]), 4)]


def poly_loop(pts):
    pts = [_r(p) for p in pts]
    return {"start": pts[0], "segs": [{"type": "line", "to": p} for p in pts[1:] + pts[:1]]}


def band_loop(left, right):
    """Closed loop: spline along `left`, line across, spline back along `right`, line to start."""
    L = [_r(p) for p in left]
    R = [_r(p) for p in right][::-1]
    return {"start": L[0], "segs": [{"type": "spline", "pts": L[1:]}, {"type": "line", "to": R[0]},
                                    {"type": "spline", "pts": R[1:]}, {"type": "line", "to": L[0]}]}


def pick_fit_indices(s, dense_mask, coarse=4.0):
    """Indices of fit points: every `coarse` mm, every node where dense_mask, plus the ends."""
    idx = [0]
    last = s[0]
    for i in range(1, len(s) - 1):
        if dense_mask[i] or s[i] - last >= coarse:
            idx.append(i)
            last = s[i]
    idx.append(len(s) - 1)
    return np.array(sorted(set(idx)))


class ArmDesign:
    """One arm: geometry in c-coords, world frames, PartSpec and beam input."""

    def __init__(self, h: Helmet, hub: HubGeom, g: dict, name: str, sc: dict, site: dict, depth_base: float,
                 pretilt: float = 0.0, hub_poly: Polygon | None = None, seat_xy=None):
        self.h, self.hub, self.g, self.name, self.sc, self.site = h, hub, g, name, sc, site
        self.kind = sc["arm"]
        self.t = float(sc["t"])
        self.W = float(g["arm_w"])
        self.depth_base = float(depth_base)
        self.pretilt = float(pretilt) if self.kind == "cantilever" else 0.0
        self.hub_poly = hub_poly
        a = site["axis"]
        self.a = a
        self.pin_min = g["eye_h"] / 2 + 0.5
        self.foot_t = max(float(g["foot_t"]), self.t + 1.0) if self.kind == "cantilever" else max(float(g["foot_t"]), self.t)
        self.E = site["back"] + a * (self.depth_base - g["floor_t"] - self.pin_min)
        self.pe = rot2([1.0, 0.0], self.pretilt)
        self.qe = rot2([0.0, 1.0], self.pretilt)
        if self.kind == "cantilever":
            self._layout_cantilever(seat_xy)
        else:
            self._layout_bow()
        self._build_bands()

    # ---- frames ----------------------------------------------------------
    def c2w(self, c):
        c = np.asarray(c, float)
        return self.E + c[..., 0:1] * self.p + c[..., 1:2] * self.q

    def w2c(self, P):
        d = np.asarray(P, float) - self.E
        return np.array([d @ self.p, d @ self.q])

    def v2c(self, v):
        return np.array([np.dot(v, self.p), np.dot(v, self.q)])

    def c2l(self, c):
        """c-coords -> arm-local 2D (x along u, y along n of the first seat)."""
        c = np.atleast_2d(np.asarray(c, float))
        return (c - self.Q0c) @ np.column_stack([self.u2, self.n2])

    # ---- layout ----------------------------------------------------------
    def _layout_cantilever(self, seat_xy):
        hub, g = self.hub, self.g
        Qu = hub.under_point_world(seat_xy[0], seat_xy[1])
        self.p, self.q = plane_basis(self.E, self.a, Qu)
        self.wc = np.cross(self.p, self.q)
        origin, u, n = seat_frame(hub, g, Qu, self.wc, self.E)
        self.seats = [dict(origin=origin, u=u, n=n)]
        self._finish_frames()
        Lf, t = g["foot_len"], self.t
        s0 = self.seats_c[0]
        Bf = s0["o"] + s0["u"] * Lf / 2 + s0["n"] * (t / 2 + FOOT_GAP)
        T = self.pe * (g["eye_len"] / 2 - 1.0)
        # shell contour in polar form about the in-plane projection of the helmet centre
        Op = self.w2c(self.h.center)
        Op3 = self.c2w(Op)

        def rho_shell(phi):
            d = np.cos(phi) * self.p + np.sin(phi) * self.q
            tt = self.h.ray_hit("shell_inner", Op3, d, tmax=220.0, step=1.0)
            return tt if tt is not None else 200.0

        def ang(c):
            v = c - Op
            return np.arctan2(v[1], v[0])
        phB, phT = ang(Bf), ang(T)
        dphi = (phT - phB + np.pi) % (2 * np.pi) - np.pi
        hB = rho_shell(phB) - np.linalg.norm(Bf - Op)
        hT = rho_shell(phT) - np.linalg.norm(T - Op)
        arc = abs(dphi) * np.linalg.norm(Bf - Op)
        # while under the hub the band must sit below the hub underside: hold this radial stand-off first
        h_under = g["glue_gap"] + g["hub_t"] + t / 2 + 1.2
        h1 = max(hB, h_under)
        rB = np.linalg.norm(Bf - Op)
        lam0 = min(0.45, 10.0 / max(arc, 1.0))          # first guide point >= 10 mm after the foot
        M = int(np.clip(arc / 9.0, 4, 24))
        pts = [Bf]
        for lam in np.linspace(lam0, 0.9, M):
            ph = phB + lam * dphi
            mu = (lam - lam0) / (1.0 - lam0)
            sm = mu * mu * (3 - 2 * mu)
            rr = rho_shell(ph) - (h1 + (hT - h1) * sm)
            pts.append(Op + rr * np.array([np.cos(ph), np.sin(ph)]))
        pts.append(T)
        path = spline_path(pts, s0["u"], -self.pe)
        pre = np.array([Bf - s0["u"] * 2.0, Bf - s0["u"] * 1.0])
        self.bands = [dict(nodes=np.vstack([pre, path]), n_pre=2, wire=True)]

    def _layout_bow(self):
        """Symmetric bow: on each rail a foot pointing outward, a U-turn folding the band back under the rail,
        then a long run in to the eye.  The fold gives sideways give, so pushing the eye toward the shell bends
        the runs instead of stretching them (no snap-through, no truss lock)."""
        hub, g = self.hub, self.g
        eX = np.array([1.0, 0.0, 0.0])
        self.p = _unit(eX - (eX @ self.a) * self.a)
        self.q = -self.a
        self.wc = np.cross(self.p, self.q)
        seats = []
        for side in (-1.0, 1.0):
            start = self.E + side * g["bow_foot_x"] * self.p - 30.0 * self.q
            tt = hub.under_hit(start, self.q, tmax=90.0)
            if tt is None:
                raise ValueError(f"{self.name}: bow foot does not land on the hub")
            Qu = start + tt * self.q
            origin, u, n = seat_frame(hub, g, Qu, self.wc, Qu + side * 200.0 * self.p)     # u points outward
            seats.append(dict(origin=origin, u=u, n=n))
        # arm-local frame must be right-handed with z = u x n the same for both feet: use the left foot
        self.seats = seats
        self._finish_frames()
        Lf, t = g["foot_len"], self.t
        r = t / 2 + g["bow_inner_r"]
        self.bands = []
        for k, side in enumerate((-1.0, 1.0)):
            sc_ = self.seats_c[k]
            o, u, n = sc_["o"], sc_["u"], sc_["n"]
            Bf = o + u * Lf / 2 + n * (t / 2 + FOOT_GAP)
            cu = Bf + n * r
            th_ = np.linspace(0, np.pi, 13)
            arc = np.array([cu - n * r * np.cos(a_) + u * r * np.sin(a_) for a_ in th_])
            P1 = arc[-1]
            T = side * self.pe * (g["eye_len"] / 2 - 1.0)
            pts = [P1]
            # keep the run below the hub underside where it passes under the rail's inner edge
            xi_g = side * (g["hub_window_half_w"] + 2.0)
            if abs(P1[0]) - abs(xi_g) > 6.0:
                tt = hub.under_hit(self.c2w(np.array([xi_g, -40.0])), self.q, tmax=90.0)
                if tt is not None:
                    lam_ = (xi_g - P1[0]) / (T[0] - P1[0])
                    eta_line = P1[1] + lam_ * (T[1] - P1[1])
                    eta_max = (-40.0 + tt) - t / 2 - 2.0
                    if eta_line > eta_max:
                        pts.append(np.array([xi_g, eta_max]))
            pts.append(T)
            run = spline_path(pts, -u, -side * self.pe)
            pre = np.array([Bf - u * 2.0, Bf - u * 1.0])
            nodes = resample(np.vstack([pre, arc, run[1:]]), 1.0)
            s_run = 3.0 + np.pi * r                       # arc length where the run starts
            self.bands.append(dict(nodes=nodes, n_pre=2, wire=(side > 0), s_wire=s_run + 3.0))

    def _finish_frames(self):
        s = self.seats[0]
        self.u, self.n = s["u"], s["n"]
        self.w = np.cross(self.u, self.n)            # arm-local z (extrusion direction)
        self.origin = s["origin"]
        self.seats_c = [dict(o=self.w2c(k["origin"]), u=self.v2c(k["u"]), n=self.v2c(k["n"])) for k in self.seats]
        self.Q0c, self.u2, self.n2 = self.seats_c[0]["o"], self.seats_c[0]["u"], self.seats_c[0]["n"]

    # ---- bands -----------------------------------------------------------
    def _build_bands(self):
        g = self.g
        for b in self.bands:
            nodes = b["nodes"]
            s = arc_len(nodes)
            L = s[-1]
            b["s"], b["L"] = s, L
            b["th"] = thickness_profile(s, L, self.t, g["neck_len"], g["neck_ratio"])
            tau = tangents(nodes)
            nu = np.c_[-tau[:, 1], tau[:, 0]]
            b["tau"], b["nu"] = tau, nu
            b["sigma"] = 1.0 if (nu[-1] @ self.qe) > 0 else -1.0      # +nu or -nu points to the shell
            # wire groove range along this band (None = no groove)
            b["groove"] = None
            if b["wire"] and g["groove_w"] > 0 and g["groove_d"] > 0:
                s_a = b.get("s_wire", 2.0 + 4.0)
                s_b = L - 1.5 - (g["neck_len"] + 2.0 if g["neck_len"] > 0 else 0.0) - 3.0
                if s_b - s_a >= 12:
                    b["groove"] = (s_a, s_b)
        self.groove_d = min(g["groove_d"], 0.4 * self.t)

    def _width_eff(self, b, s_mid, t_el):
        """Equivalent width per element: the grooved stretch gets the width whose plain rectangle has the same
        second moment as the grooved section."""
        from .mech.section import section_properties
        W = np.full(len(s_mid), self.W)
        if b["groove"] is not None:
            s_a, s_b = b["groove"]
            m = (s_mid >= s_a) & (s_mid <= s_b)
            if m.any():
                sp = section_properties(self.W, t_el[m], {"w": self.g["groove_w"], "d": self.groove_d})
                W[m] = self.W * np.asarray(sp.I) / np.asarray(sp.I_gross)
        return W

    @property
    def free_length(self):
        return float(sum(b["L"] - 2.0 for b in self.bands))

    # ---- beam model input (c-coords) -------------------------------------
    def beam_input(self):
        g = self.g
        eye_h = g["eye_h"]
        if self.kind == "cantilever":
            b = self.bands[0]
            nodes = b["nodes"][b["n_pre"]:]
            th = b["th"][b["n_pre"]:]
            T = nodes[-1]
            n_ext = max(2, int(round(np.linalg.norm(T) / 1.0)))
            ext = np.array([T * (1 - k / n_ext) for k in range(1, n_ext + 1)])
            allnodes = np.vstack([nodes, ext])
            tb = 0.5 * (th[:-1] + th[1:])
            sb = 0.5 * (b["s"][b["n_pre"]:][:-1] + b["s"][b["n_pre"]:][1:])
            t_el = np.r_[tb, np.full(n_ext, eye_h)]
            b_el = np.r_[self._width_eff(b, sb, tb), np.full(n_ext, self.W)]
            return dict(nodes=allnodes, t=t_el, b=b_el, clamped=[0], load_node=len(allnodes) - 1, n_band=len(nodes))
        bl, br = self.bands
        nl = bl["nodes"][bl["n_pre"]:]
        tl = bl["th"][bl["n_pre"]:]
        nr = br["nodes"][br["n_pre"]:][::-1]
        tr = br["th"][br["n_pre"]:][::-1]
        n_ext = max(2, int(round(np.linalg.norm(nl[-1]) / 1.0)))
        extl = np.array([nl[-1] * (1 - k / n_ext) for k in range(1, n_ext + 1)])
        extr = np.array([nr[0] * (k / n_ext) for k in range(1, n_ext)])
        allnodes = np.vstack([nl, extl, extr, nr]) if len(extr) else np.vstack([nl, extl, nr])
        tbl, tbr = 0.5 * (tl[:-1] + tl[1:]), 0.5 * (tr[:-1] + tr[1:])
        sl = bl["s"][bl["n_pre"]:]
        sr = br["s"][br["n_pre"]:][::-1]
        t_el = np.r_[tbl, np.full(n_ext, eye_h), np.full(n_ext, eye_h), tbr]
        b_el = np.r_[self._width_eff(bl, 0.5 * (sl[:-1] + sl[1:]), tbl), np.full(2 * n_ext, self.W),
                     self._width_eff(br, 0.5 * (sr[:-1] + sr[1:]), tbr)]
        assert len(t_el) == len(allnodes) - 1 == len(b_el), (len(t_el), len(b_el), len(allnodes))
        return dict(nodes=allnodes, t=t_el, b=b_el, clamped=[0, len(allnodes) - 1], load_node=len(nl) + n_ext - 1, n_band=len(nl))

    # ---- PartSpec ----------------------------------------------------------
    def _in_hub_plan(self, c):
        if self.hub_poly is None:
            return False
        l = self.hub.to_local(self.c2w(np.asarray(c, float)))
        return self.hub_poly.buffer(2.0).contains(Point(l[0], l[1]))

    def partspec(self):
        g = self.g
        W, t = self.W, self.t
        feats = []
        post_rects = []
        for bi, b in enumerate(self.bands):
            nodes, th, nu, s, L = b["nodes"], b["th"], b["nu"], b["s"], b["L"]
            dense = np.abs(np.gradient(th)) > 1e-6
            dense = dense | np.r_[dense[1:], False] | np.r_[False, dense[:-1]]
            # fit points every node where the band turns sharply (U-turns, the bend off the foot) and at both
            # ends, so the interpolating spline cannot bulge past the true surface
            ang = np.arctan2(b["tau"][:, 1], b["tau"][:, 0])
            turn = np.abs(np.gradient(np.unwrap(ang))) / np.maximum(np.gradient(s), 1e-9)
            dense = dense | (turn > 0.03) | (s < 9.0) | (s > L - 4.0)
            idx = pick_fit_indices(s, dense)
            left = self.c2l(nodes[idx] + nu[idx] * th[idx, None] / 2)
            right = self.c2l(nodes[idx] - nu[idx] * th[idx, None] / 2)
            feats.append(dict(name=f"Band{bi + 1}" if len(self.bands) > 1 else "Band", op="add", type="extrude", plane="XY",
                              offset=-W / 2, depth=W, profile=dict(outer=band_loop(left, right), holes=[])))
        # feet
        for k, sc_ in enumerate(self.seats_c):
            Lf, ft = g["foot_len"], self.foot_t
            o, u, n = sc_["o"], sc_["u"], sc_["n"]
            if self.kind == "cantilever":      # gusset from the foot's head-side face down to the band
                poly = [o - u * Lf / 2, o + u * Lf / 2, o + u * (Lf / 2 + (ft - t) * 1.6) + n * t, o + u * Lf / 2 + n * ft, o - u * Lf / 2 + n * ft]
            else:                              # the bow folds back right after the foot: plain block
                poly = [o - u * Lf / 2, o + u * Lf / 2, o + u * Lf / 2 + n * ft, o - u * Lf / 2 + n * ft]
            feats.append(dict(name=f"Foot{k + 1}" if len(self.seats_c) > 1 else "Foot", op="add", type="extrude", plane="XY",
                              offset=-W / 2, depth=W, profile=dict(outer=poly_loop(self.c2l(poly)), holes=[])))
        # eye block
        el, eh = g["eye_len"], g["eye_h"]
        pe, qe = self.pe, self.qe
        eye = [-pe * el / 2 - qe * eh / 2, pe * el / 2 - qe * eh / 2, pe * el / 2 + qe * eh / 2, -pe * el / 2 + qe * eh / 2]
        feats.append(dict(name="EyeBlock", op="add", type="extrude", plane="XY", offset=-W / 2, depth=W,
                          profile=dict(outer=poly_loop(self.c2l(eye)), holes=[])))
        # wire posts + groove on the shell side of bands that carry the wire
        gw, gd, ph = g["groove_w"], g["groove_d"], g["post_h"]
        for bi, b in enumerate(self.bands):
            if b["groove"] is None:
                continue
            nodes, th, nu, tau, s, L, sg = b["nodes"], b["th"], b["nu"], b["tau"], b["s"], b["L"], b["sigma"]
            s_a, s_b = b["groove"]
            gd = self.groove_d
            if ph > 0:
                sp = s_a + 6.0
                while sp < s_b - 5.0:
                    i = int(np.argmin(np.abs(s - sp)))
                    c0 = nodes[i]
                    if not self._in_hub_plan(c0):
                        surf = c0 + sg * nu[i] * th[i] / 2
                        rect = [surf - tau[i] * 2 - sg * nu[i] * 0.3, surf + tau[i] * 2 - sg * nu[i] * 0.3,
                                surf + tau[i] * 2 + sg * nu[i] * ph, surf - tau[i] * 2 + sg * nu[i] * ph]
                        post_rects.append(rect)
                    sp += g["post_pitch"]
            m = (s >= s_a) & (s <= s_b)
            ii = np.nonzero(m)[0][::4]
            if len(ii) >= 4:
                inner = self.c2l(nodes[ii] + sg * nu[ii] * (th[ii, None] / 2 - gd))
                outer = self.c2l(nodes[ii] + sg * nu[ii] * (th[ii, None] / 2 + ph + 0.8))
                b["groove_loop"] = band_loop(inner, outer)
        for k, rect in enumerate(post_rects):
            feats.append(dict(name=f"WirePost{k + 1}", op="add", type="extrude", plane="XY", offset=-W / 2, depth=W,
                              profile=dict(outer=poly_loop(self.c2l(rect)), holes=[])))
        for bi, b in enumerate(self.bands):
            if "groove_loop" in b:
                feats.append(dict(name="WireGroove", op="cut", type="extrude", plane="XY", offset=-gw / 2, depth=gw,
                                  profile=dict(outer=b["groove_loop"], holes=[])))
        # click ridges on the +Z face of the eye block
        rh, rw = g["ridge_h"], g["ridge_w"]
        if g["click_range"] > 0 and rh > 0:
            nr = int(eh // 1.0) - 1
            k0 = -(nr - 1) / 2.0
            c0 = qe * k0
            rect = [c0 - pe * el / 2 - qe * rw / 2, c0 + pe * el / 2 - qe * rw / 2, c0 + pe * el / 2 + qe * rw / 2, c0 - pe * el / 2 + qe * rw / 2]
            d = (self.c2l(qe)[0] - self.c2l([0, 0])[0])
            feats.append(dict(name="ClickRidges", op="add", type="extrude", plane="XY", offset=W / 2 - 0.05, depth=rh + 0.05,
                              profile=dict(outer=poly_loop(self.c2l(rect)), holes=[]),
                              pattern=dict(dir=[round(float(d[0]), 5), round(float(d[1]), 5), 0.0], count=nr)))
        # pin hole (through, along the width)
        cen = self.c2l([0.0, 0.0])[0]
        feats.append(dict(name="PinHole", op="cut", type="extrude", plane="XY", offset=-W / 2 - 1.0, depth=W + 2.0 + rh + 1.0,
                          profile=dict(outer={"circle": {"c": _r(cen), "r": g["pin_tap_d"] / 2}}, holes=[])))
        # foot screw holes (axis in the arm plane): revolve cuts
        r = g["screw_clear_d"] / 2
        for k, sc_ in enumerate(self.seats_c):
            o, u, n = sc_["o"], sc_["u"], sc_["n"]
            ft = self.foot_t
            prof = [o - n * 0.5, o + u * r - n * 0.5, o + u * r + n * (ft + 0.5), o + n * (ft + 0.5)]
            ax = self.c2l([o - n * 2.0, o + n * (ft + 2.0)])
            feats.append(dict(name=f"FootScrewHole{k + 1}" if len(self.seats_c) > 1 else "FootScrewHole", op="cut", type="revolve",
                              plane="XY", profile=dict(outer=poly_loop(self.c2l(prof)), holes=[]),
                              axis=[_r(ax[0]), _r(ax[1])]))
        centre_local = [self.c2l(b["nodes"]).round(3).tolist() for b in self.bands]
        return dict(
            name=f"Arm_{self.name}", kind="arm", role="flex",
            placement=dict(origin=self.origin.round(4).tolist(), x=self.u.round(6).tolist(), y=self.n.round(6).tolist(),
                           z=self.w.round(6).tolist()),
            features=feats,
            print=dict(up=[0, 0, 1], notes="Print lying on its side (as modelled, +Z up) so the lines run along the arm. No supports."),
            meta=dict(site=self.name, arm=self.kind, thickness=t, width=W, free_length=round(self.free_length, 1), foot_t=self.foot_t,
                      centreline=centre_local, filament=self.sc.get("filament")),
        )

    # ---- cup frames --------------------------------------------------------
    def cup_axes(self, extra_rot=0.0):
        """World unit vectors (x toward the root side, y, z = toward the head) of the cup for tip rotation = pretilt+extra."""
        pe = rot2([1.0, 0.0], self.pretilt + extra_rot)
        qe = rot2([0.0, 1.0], self.pretilt + extra_rot)
        x = pe[0] * self.p + pe[1] * self.q
        z = -(qe[0] * self.p + qe[1] * self.q)
        y = np.cross(z, x)
        return x, y, z

    def ridge_side(self):
        x, y, z = self.cup_axes()
        return 1 if float(y @ self.w) > 0 else -1
