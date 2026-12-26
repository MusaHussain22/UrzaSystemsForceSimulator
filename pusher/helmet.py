"""Helmet geometry at run time: radial surface maps and the electrode site table.

The maps were ray-cast from the user's SolidWorks assembly (see tools/ in the build notes).
A surface is stored as radius(az, el) measured from ``center``; 1 degree grid.
"""
from __future__ import annotations
import json, os
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "helmet_data")


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Helmet:
    def __init__(self, data_dir: str = DATA_DIR):
        z = np.load(os.path.join(data_dir, "radial_maps.npz"))
        self.center = z["center"].astype(float)
        # directions with no surface (below the helmet rim) read as "infinitely far"
        self.maps = {k: np.nan_to_num(z[k].astype(float), nan=1.0e6) for k in ("shell_inner", "shell_outer", "head")}
        s = json.load(open(os.path.join(data_dir, "sites.json")))
        self.cartridge = s["cartridge"]
        self.sites = {d["name"]: d for d in s["sites"]}
        self.data_dir = data_dir

    # ---- radial maps ---------------------------------------------------
    def radius(self, which: str, dirs) -> np.ndarray:
        """Bilinear radius lookup for unit direction(s) (n,3) from the map centre."""
        m = self.maps[which]
        d = np.atleast_2d(np.asarray(dirs, float))
        d = d / np.linalg.norm(d, axis=1, keepdims=True)
        az = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 360.0
        el = np.degrees(np.arcsin(np.clip(d[:, 2], -1, 1))) + 90.0
        a0 = np.floor(az).astype(int) % 360
        a1 = (a0 + 1) % 360
        fa = az - np.floor(az)
        e0 = np.clip(np.floor(el).astype(int), 0, 179)
        fe = el - e0
        r = (m[e0, a0] * (1 - fa) + m[e0, a1] * fa) * (1 - fe) + (m[e0 + 1, a0] * (1 - fa) + m[e0 + 1, a1] * fa) * fe
        return r

    def radial_clearance(self, which: str, pts) -> np.ndarray:
        """surface radius minus point radius along the same ray (>0: point is inside the surface)."""
        p = np.atleast_2d(np.asarray(pts, float)) - self.center
        r = np.linalg.norm(p, axis=1)
        return self.radius(which, p) - r

    def ray_hit(self, which: str, p, d, tmax: float = 150.0, step: float = 0.5):
        """Distance t >= 0 along ray p + t d to the first crossing of the surface, or None."""
        p = np.asarray(p, float)
        d = _unit(d)
        ts = np.arange(0.0, tmax + step, step)
        f = self.radial_clearance(which, p[None, :] + ts[:, None] * d[None, :])
        sgn = f > 0
        idx = np.nonzero(sgn[1:] != sgn[:-1])[0]
        if len(idx) == 0:
            return None
        lo, hi = ts[idx[0]], ts[idx[0] + 1]
        flo = f[idx[0]]
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            fm = self.radial_clearance(which, (p + mid * d)[None, :])[0]
            if (fm > 0) == (flo > 0):
                lo, flo = mid, fm
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def surface_points_near(self, which: str, p, half_angle_deg: float = 25.0, n: int = 21) -> np.ndarray:
        """Patch of surface points around the radial direction of p (for true-distance checks)."""
        d0 = _unit(np.asarray(p, float) - self.center)
        # tangent basis
        h = np.array([0.0, 0.0, 1.0]) if abs(d0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        t1 = _unit(np.cross(d0, h))
        t2 = np.cross(d0, t1)
        a = np.radians(np.linspace(-half_angle_deg, half_angle_deg, n))
        A, B = np.meshgrid(a, a)
        dirs = d0[None, :] + np.tan(A).ravel()[:, None] * t1[None, :] + np.tan(B).ravel()[:, None] * t2[None, :]
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        return self.center + dirs * self.radius(which, dirs)[:, None]

    def distance(self, which: str, pts, half_angle_deg: float = 25.0) -> np.ndarray:
        """Approximate true (not radial) distance from each point to the surface; sign as radial_clearance."""
        pts = np.atleast_2d(np.asarray(pts, float))
        out = np.empty(len(pts))
        sign = np.sign(self.radial_clearance(which, pts))
        for i, p in enumerate(pts):
            s = self.surface_points_near(which, p, half_angle_deg)
            out[i] = np.min(np.linalg.norm(s - p, axis=1)) * (sign[i] if sign[i] != 0 else 1.0)
        return out

    def normal_out(self, which: str, p) -> np.ndarray:
        """Outward unit normal of the surface at the point where the ray centre->p crosses it."""
        d0 = _unit(np.asarray(p, float) - self.center)
        h = np.array([0.0, 0.0, 1.0]) if abs(d0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        t1 = _unit(np.cross(d0, h))
        t2 = np.cross(d0, t1)
        e = np.radians(3.0)
        def sp(d):
            d = _unit(d)
            return self.center + d * self.radius(which, d)[0]
        a = sp(d0 + np.tan(e) * t1) - sp(d0 - np.tan(e) * t1)
        b = sp(d0 + np.tan(e) * t2) - sp(d0 - np.tan(e) * t2)
        n = _unit(np.cross(a, b))
        return n if n @ d0 > 0 else -n

    # ---- sites -----------------------------------------------------------
    def site(self, name: str) -> dict:
        """Site record with numpy arrays; supports the mirrored dummy 'GND_L'."""
        if name == "GND_L":
            s = self.sites["GND"]
            m = np.array([-1.0, 1.0, 1.0])
            return dict(name="GND_L", cyton="(dummy)", back=np.array(s["back"]) * m, axis=_unit(np.array(s["axis"]) * m),
                        tip=np.array(s["tip"]) * m, shell_gap=s["shell_gap"], cad_scalp_gap=s["cad_scalp_gap"], dummy=True)
        s = self.sites[name]
        return dict(name=name, cyton=s["cyton"], back=np.array(s["back"], float), axis=_unit(s["axis"]),
                    tip=np.array(s["tip"], float), shell_gap=s["shell_gap"], cad_scalp_gap=s["cad_scalp_gap"], dummy=False)
