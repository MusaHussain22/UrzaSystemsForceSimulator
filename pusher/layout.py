"""Hub layout: frame on the helmet roof, fitted top surface, U-shaped outline, arm planes and seats."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import box, Polygon
from .helmet import Helmet, _unit
from .config import BOW_SITES

GRID_STEP = 3.0


class HubGeom:
    """Hub frame + height-field of the hub top/underside in hub-local coordinates."""

    def __init__(self, h: Helmet, g: dict):
        self.h, self.g = h, g
        cy = g["hub_center_y"]
        t = h.ray_hit("shell_inner", [0.0, cy, 60.0], [0, 0, 1])
        P = np.array([0.0, cy, 60.0 + t])
        zh = h.normal_out("shell_inner", P)
        zh[0] = 0.0
        self.z = _unit(zh)
        self.x = np.array([1.0, 0.0, 0.0])
        self.y = np.cross(self.z, self.x)
        self.origin = P
        self.R = np.column_stack([self.x, self.y, self.z])       # local -> world
        hw = g["hub_half_w"] + 9.0
        self.gx = np.arange(-hw, hw + 1e-6, GRID_STEP)
        self.gy = np.arange(-84.0, 87.0 + 1e-6, GRID_STEP)
        top = np.full((len(self.gy), len(self.gx)), np.nan)
        for j, yy in enumerate(self.gy):
            for i, xx in enumerate(self.gx):
                p0 = self.to_world([xx, yy, -95.0])
                if h.radial_clearance("shell_inner", p0[None, :])[0] <= 1.0:
                    continue                      # start point is not inside the shell: no valid hit
                th = h.ray_hit("shell_inner", p0, self.z, tmax=140.0, step=1.0)
                if th is not None:
                    top[j, i] = th - 95.0 - g["glue_gap"]
        if np.isnan(top).any():                   # extend from the nearest valid sample (only ever outside the outline)
            from scipy.ndimage import distance_transform_edt
            m = np.isnan(top)
            idx = distance_transform_edt(m, return_distances=False, return_indices=True)
            top = top[tuple(idx)]
        self.top = gaussian_filter(top, 0.8, mode="nearest")
        self._top_i = RegularGridInterpolator((self.gy, self.gx), self.top, bounds_error=False, fill_value=None)
        # underside: offset by the hub thickness measured along the surface normal (the roof is steep at the rails)
        gy_, gx_ = np.gradient(gaussian_filter(self.top, 1.5, mode="nearest"), GRID_STEP)
        cos = 1.0 / np.sqrt(1.0 + gx_ ** 2 + gy_ ** 2)
        self.under = self.top - g["hub_t"] / np.clip(cos, 0.42, 1.0)
        self._under_i = RegularGridInterpolator((self.gy, self.gx), self.under, bounds_error=False, fill_value=None)

    # --- frames
    def to_world(self, p):
        return self.origin + self.R @ np.asarray(p, float)

    def to_local(self, p):
        return self.R.T @ (np.asarray(p, float) - self.origin)

    def vec_local(self, v):
        return self.R.T @ np.asarray(v, float)

    def vec_world(self, v):
        return self.R @ np.asarray(v, float)

    # --- surfaces (local)
    def top_z(self, x, y):
        return float(self._top_i([[y, x]])[0])

    def under_z(self, x, y):
        return float(self._under_i([[y, x]])[0])

    def under_point_world(self, x, y):
        return self.to_world([x, y, self.under_z(x, y)])

    def under_normal_in_world(self, x, y):
        """Unit normal of the underside pointing away from the shell (toward the head), world coords."""
        e = 2.0
        dzdx = (self.under_z(x + e, y) - self.under_z(x - e, y)) / (2 * e)
        dzdy = (self.under_z(x, y + e) - self.under_z(x, y - e)) / (2 * e)
        n = _unit([dzdx, dzdy, -1.0])
        return self.vec_world(n)

    def under_hit(self, p_world, d_world, tmax=80.0, step=0.25):
        """Distance along a world ray to the first crossing of the hub underside surface, or None."""
        p = self.to_local(p_world)
        d = self.vec_local(_unit(d_world))
        ts = np.arange(0.0, tmax + step, step)
        pts = p[None, :] + ts[:, None] * d[None, :]
        f = pts[:, 2] - self._under_i(np.c_[pts[:, 1], pts[:, 0]])
        s = f > 0
        idx = np.nonzero(s[1:] != s[:-1])[0]
        if len(idx) == 0:
            return None
        lo, hi = ts[idx[0]], ts[idx[0] + 1]
        flo = f[idx[0]]
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            q = p + mid * d
            fm = q[2] - self.under_z(q[0], q[1])
            if (fm > 0) == (flo > 0):
                lo, flo = mid, fm
            else:
                hi = mid
        return 0.5 * (lo + hi)


def _poly_to_loop(poly: Polygon) -> dict:
    c = list(poly.exterior.coords)[:-1]
    return {"start": [round(c[0][0], 3), round(c[0][1], 3)],
            "segs": [{"type": "line", "to": [round(x, 3), round(y, 3)]} for x, y in c[1:] + c[:1]]}


def hub_outline(hub: HubGeom, g: dict, y_cz: float, y_pz: float, cup_r: float):
    """U-shaped plan outline (local XY). Returns (shapely polygon, y_front_bar_centre, y_rear_seat)."""
    Xo, Xi = g["hub_half_w"], g["hub_window_half_w"]
    y_wf = y_cz + cup_r + 7.0            # window front edge
    y_f = y_wf + 18.0                    # hub front edge
    y_r = y_pz - cup_r - 16.0            # hub rear edge (rails only)
    outer = box(-Xo, y_r, Xo, y_f).buffer(-10, join_style=1).buffer(10, join_style=1, quad_segs=5)
    win = box(-Xi, y_r - 40, Xi, y_wf).buffer(-6, join_style=1).buffer(6, join_style=1, quad_segs=5)
    U = outer.difference(win)
    # round the two inner rear rail corners a little
    U = U.buffer(-2.5, join_style=1).buffer(2.5, join_style=1, quad_segs=4).simplify(0.05)
    if U.geom_type != "Polygon":
        U = max(U.geoms, key=lambda a: a.area)
    return U, y_wf + 9.0, y_r + 9.5


def plane_basis(S, a, toward):
    """In-plane basis for an arm plane through S containing the electrode axis a and the point `toward`.
    p: unit, perpendicular to a, pointing from S toward `toward`; q = -a (toward the shell)."""
    a = _unit(a)
    v = np.asarray(toward, float) - np.asarray(S, float)
    p = _unit(v - (v @ a) * a)
    return p, -a


def seat_frame(hub: HubGeom, g: dict, Q_under, w_plane, toward):
    """Seat frame on the hub underside at world point Q_under for an arm plane with normal w_plane.
    Returns (origin, u, n): n in-plane, pointing to the head; u in-plane, along the underside, toward `toward`."""
    ql = hub.to_local(Q_under)
    N = hub.under_normal_in_world(ql[0], ql[1])
    w = _unit(w_plane)
    n = _unit(N - (N @ w) * w)
    v = np.asarray(toward, float) - np.asarray(Q_under, float)
    u = _unit(v - (v @ n) * n - (v @ w) * w)
    origin = np.asarray(Q_under, float) - n * g["seat_depth"]
    return origin, u, n
