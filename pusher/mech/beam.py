"""Planar large-deflection beam model of a printed compliant arm (SPEC.md section 4).

    from pusher.mech.beam import ArmModel
    m = ArmModel(nodes, t, b, E, G=None, groove=None, clamped=[0], load_node=k, load_dir=(dx, dy))
    r = m.solve(delta_max=20.0, steps=40)
    r.delta, r.force, r.k0
    r.force_at(d), r.shape_at(d), r.tip_rotation_at(d), r.max_strain_at(d), r.strain_profile_at(d)

Formulation
-----------
* Co-rotational 2-node frame elements (Crisfield), 3 DOF per node (ux, uy, theta). Each element
  carries a rigid-body frame that follows its chord; the deformation measured in that frame
  (stretch + two end rotations) is small for ~1 mm elements, so a linear local law is used while
  the rigid motion is treated exactly. This captures large rotations, the change of lever arm as
  the arm bends, and membrane (stretching) stiffening of clamped-clamped bows.
* The initial geometry is the polyline itself: elements are straight, kinks between elements are
  rigid and stress-free. With ~1 mm spacing this represents curved arms well.
* Linear-elastic material. Local law: N = EA*e, Euler-Bernoulli bending; if ``G`` is given the
  elements become Timoshenko (shear-flexible, shear factor 5/6), otherwise shear is ignored.
* Per-element section (thickness ``t`` in the bending direction, width ``b``), optional wire
  groove through ``pusher.mech.section``. The groove reduces A and I and increases the
  extreme-fibre distance; the small sideways shift of the centroid line is NOT modelled.
* Displacement control: the load node's displacement component along ``load_dir`` is prescribed
  (0 .. delta_max); the node is free to slide perpendicular to ``load_dir`` and to rotate
  (a frictionless contact). ``force`` is the load that must be applied along ``load_dir`` to hold
  that displacement, i.e. the contact force (positive = the arm resists the push).
* Newton-Raphson with a consistent tangent, tangent predictor, backtracking line search and
  automatic step halving. ``solve`` never raises on non-convergence: it returns the steps that
  converged with ``converged = False`` and a ``message``.

Scaling / caching
-----------------
The problem is solved once with a unit modulus and cached (module-level LRU keyed on the
geometry, section, supports, load direction, G/E, delta_max and steps). Shapes and strains do not
depend on E and forces are proportional to it, so changing the filament or the calibration factor
costs nothing. Linear algebra: ``scipy.linalg.solve_banded`` when scipy is importable (it is a
declared runtime dependency of the project), otherwise a dense numpy solve (slower, same result).

Units: mm, N, MPa, radians. Strains are dimensionless fractions (0.01 = 1 %).
"""
from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Mapping, Optional, Sequence

import numpy as np

from .section import section_properties

try:  # scipy is a project dependency; fall back to dense numpy if it is missing
    from scipy.linalg import cholesky_banded as _cholesky_banded
    from scipy.linalg import solve_banded as _solve_banded
    HAVE_BANDED = True
except Exception:  # pragma: no cover - exercised only without scipy
    _solve_banded = _cholesky_banded = None
    HAVE_BANDED = False

__all__ = ["ArmModel", "ArmResult", "cantilever_tip_deflection", "clear_cache", "HAVE_BANDED"]

_TWO_PI = 2.0 * np.pi
_BW = 5                      # half bandwidth of a 3-DOF-per-node chain
_SHEAR_FACTOR = 5.0 / 6.0    # rectangular section


# ----------------------------------------------------------------------------------------------
# result
# ----------------------------------------------------------------------------------------------
@dataclass
class ArmResult:
    """Force/deflection history of one arm.

    delta      (m,) prescribed displacement of the load node along load_dir, starting at 0
    force      (m,) contact force along load_dir (N), positive = resisting the push
    k0         initial stiffness dF/d(delta) at delta = 0 (N/mm)
    converged  True if every requested step converged
    message    "" or a human-readable reason why the solve stopped early
    delta_reached  largest converged delta (== delta[-1])

    Every ``*_at(d)`` method interpolates linearly between the stored steps and clamps ``d`` to
    [0, delta_reached]; use ``in_range(d)`` to detect a query beyond what converged.
    """

    delta: np.ndarray
    force: np.ndarray
    k0: float
    converged: bool = True
    message: str = ""
    nodes: np.ndarray = field(default=None, repr=False)        # (n,2) undeformed
    disp: np.ndarray = field(default=None, repr=False)         # (m,n,3) ux, uy, theta
    strain: np.ndarray = field(default=None, repr=False)       # (m,ne) extreme-fibre |strain|
    axial_strain: np.ndarray = field(default=None, repr=False)  # (m,ne) signed membrane strain
    axial_force: np.ndarray = field(default=None, repr=False)  # (m,ne) N
    moment: np.ndarray = field(default=None, repr=False)       # (m,ne,2) end moments, N mm
    load_node: int = 0
    load_dir: tuple = (0.0, -1.0)
    iterations: int = 0
    E: float = 1.0
    stable: np.ndarray = field(default=None, repr=False)       # (m,) bool, see stable_at

    # -- helpers -------------------------------------------------------------------------------
    @property
    def delta_reached(self) -> float:
        return float(self.delta[-1])

    def in_range(self, d) -> bool:
        return bool(np.all((np.asarray(d, dtype=float) >= 0.0) &
                           (np.asarray(d, dtype=float) <= self.delta[-1] + 1e-9)))

    def _locate(self, d):
        d = float(d)
        dl = self.delta
        if len(dl) < 2 or d <= dl[0]:
            return 0, 0, 0.0
        if d >= dl[-1]:
            return len(dl) - 1, len(dl) - 1, 0.0
        j = int(np.searchsorted(dl, d, side="right"))
        i = j - 1
        w = (d - dl[i]) / (dl[j] - dl[i])
        return i, j, float(w)

    def _interp(self, arr, d):
        i, j, w = self._locate(d)
        if i == j or w == 0.0:
            return np.array(arr[i], dtype=float, copy=True)
        return (1.0 - w) * arr[i] + w * arr[j]

    # -- contract ------------------------------------------------------------------------------
    def force_at(self, d):
        """Contact force (N) at deflection d (scalar or array). 0 for d <= 0."""
        out = np.interp(np.asarray(d, dtype=float), self.delta, self.force)
        return float(out) if np.ndim(out) == 0 else out

    def stiffness_at(self, d) -> float:
        """Tangent stiffness dF/d(delta) (N/mm) of the stored curve at d."""
        if len(self.delta) < 2:
            return float(self.k0)
        i, j, _ = self._locate(d)
        if i == j:
            i, j = (0, 1) if i == 0 else (i - 1, i)
        return float((self.force[j] - self.force[i]) / (self.delta[j] - self.delta[i]))

    def shape_at(self, d) -> np.ndarray:
        """(n,2) deformed node coordinates at deflection d."""
        return self.nodes + self._interp(self.disp, d)[:, :2]

    def tip_rotation_at(self, d) -> float:
        """Rotation (rad, counter-clockwise positive) of the load node at deflection d."""
        return float(self._interp(self.disp[:, self.load_node, 2], d))

    def slide_at(self, d) -> float:
        """Sideways travel (mm) of the load node, along (-dy, dx), at deflection d."""
        u = self._interp(self.disp[:, self.load_node, :2], d)
        return float(-self.load_dir[1] * u[0] + self.load_dir[0] * u[1])

    def strain_profile_at(self, d) -> np.ndarray:
        """(n-1,) extreme-fibre strain magnitude per element: |axial| + c_max * max end curvature."""
        return self._interp(self.strain, d)

    def max_strain_at(self, d) -> float:
        return float(np.max(self.strain_profile_at(d)))

    @property
    def unstable_from(self) -> Optional[float]:
        """Smallest stored deflection at which the equilibrium is unstable, or None.

        "Unstable" means that, with the electrode held at that depth, the arm could jump to a
        different shape (side-buckling of a bow pushed toward flat, snap-through). The curve past
        that point follows the symmetric/unbuckled path and over-estimates the force."""
        if self.stable is None:
            return None
        bad = np.flatnonzero(~self.stable)
        return float(self.delta[bad[0]]) if len(bad) else None

    def stable_at(self, d) -> bool:
        if self.stable is None:
            return True
        i, j, _ = self._locate(d)
        return bool(self.stable[i] and self.stable[j])

    def deflection_for_force(self, f: float) -> float:
        """Smallest deflection at which the stored curve reaches force f (nan if never)."""
        fr = self.force
        if f <= fr[0]:
            return float(self.delta[0])
        idx = np.nonzero(fr >= f)[0]
        if len(idx) == 0:
            return float("nan")
        j = int(idx[0])
        i = j - 1
        w = (f - fr[i]) / (fr[j] - fr[i])
        return float(self.delta[i] + w * (self.delta[j] - self.delta[i]))

    def scaled(self, factor: float) -> "ArmResult":
        """Same deformation with every modulus multiplied by ``factor`` (forces scale, shapes and
        strains do not). Arrays that do not change are shared, not copied."""
        return ArmResult(delta=self.delta, force=self.force * factor, k0=self.k0 * factor,
                         converged=self.converged, message=self.message, nodes=self.nodes,
                         disp=self.disp, strain=self.strain, axial_strain=self.axial_strain,
                         axial_force=self.axial_force * factor, moment=self.moment * factor,
                         load_node=self.load_node, load_dir=self.load_dir,
                         iterations=self.iterations, E=self.E * factor, stable=self.stable)

    def to_dict(self, shapes: bool = False) -> dict:
        """JSON-able summary (curve + flags; optionally the deformed shapes)."""
        d = {"delta": self.delta.tolist(), "force": self.force.tolist(), "k0": float(self.k0),
             "converged": bool(self.converged), "message": self.message,
             "max_strain": self.strain.max(axis=1).tolist(),
             "unstable_from": self.unstable_from,
             "tip_rotation": self.disp[:, self.load_node, 2].tolist()}
        if shapes:
            d["shapes"] = (self.nodes[None, :, :] + self.disp[:, :, :2]).tolist()
        return d


# ----------------------------------------------------------------------------------------------
# assembly bookkeeping for one set of fixed DOFs
# ----------------------------------------------------------------------------------------------
class _Assembler:
    def __init__(self, n_nodes: int, edof: np.ndarray, fixed: np.ndarray, pdof: Optional[int]):
        ndof = 3 * n_nodes
        is_fixed = np.zeros(ndof, dtype=bool)
        is_fixed[fixed] = True
        if pdof is not None:
            is_fixed[pdof] = True
        self.ndof = ndof
        self.pdof = pdof
        self.free = np.flatnonzero(~is_fixed)
        self.nf = nf = len(self.free)
        fmap = -np.ones(ndof, dtype=np.int64)
        fmap[self.free] = np.arange(nf)
        fi = fmap[edof]                                   # (ne,6)
        rows = np.broadcast_to(fi[:, :, None], (len(edof), 6, 6))
        cols = np.broadcast_to(fi[:, None, :], (len(edof), 6, 6))
        valid = (rows >= 0) & (cols >= 0)
        self.k_src = np.flatnonzero(valid.ravel())
        r = rows.ravel()[self.k_src]
        c = cols.ravel()[self.k_src]
        self.k_band = (_BW + r - c) * nf + c              # flat index into (2*_BW+1, nf)
        self.k_dense = r * nf + c
        self.edof_flat = edof.ravel()
        if pdof is not None:
            grow = np.broadcast_to(edof[:, :, None], (len(edof), 6, 6))
            gcol = np.broadcast_to(edof[:, None, :], (len(edof), 6, 6))
            m = ((rows >= 0) & (gcol == pdof)).ravel()
            self.kfp_src = np.flatnonzero(m)
            self.kfp_row = rows.ravel()[self.kfp_src]
            self.kpp_src = np.flatnonzero(((grow == pdof) & (gcol == pdof)).ravel())

    def internal(self, q: np.ndarray) -> np.ndarray:
        return np.bincount(self.edof_flat, weights=q.ravel(), minlength=self.ndof)

    def solve(self, ke: np.ndarray, rhs: np.ndarray) -> Optional[np.ndarray]:
        """Solve K_ff x = rhs; rhs is (nf,) or (nf,m). Returns None if the solve breaks down."""
        nf = self.nf
        if nf == 0:
            return np.zeros_like(rhs)
        vals = ke.ravel()[self.k_src]
        try:
            with np.errstate(all="ignore"):
                if HAVE_BANDED:
                    ab = np.bincount(self.k_band, weights=vals,
                                     minlength=(2 * _BW + 1) * nf).reshape(2 * _BW + 1, nf)
                    x = _solve_banded((_BW, _BW), ab, rhs, overwrite_ab=True, check_finite=False)
                else:
                    kd = np.bincount(self.k_dense, weights=vals, minlength=nf * nf).reshape(nf, nf)
                    x = np.linalg.solve(kd, rhs)
        except Exception:
            return None
        if not np.all(np.isfinite(x)):
            return None
        return x

    def is_stable(self, ke: np.ndarray) -> bool:
        """True if K_ff is positive definite (the equilibrium is stable with the load node held
        at its prescribed position); tested with a Cholesky factorisation."""
        nf = self.nf
        if nf == 0:
            return True
        vals = ke.ravel()[self.k_src]
        try:
            with np.errstate(all="ignore"):
                if HAVE_BANDED:
                    ab = np.bincount(self.k_band, weights=vals,
                                     minlength=(2 * _BW + 1) * nf).reshape(2 * _BW + 1, nf)
                    _cholesky_banded(ab[:_BW + 1], overwrite_ab=True, lower=False,
                                     check_finite=False)
                else:
                    kd = np.bincount(self.k_dense, weights=vals, minlength=nf * nf).reshape(nf, nf)
                    np.linalg.cholesky(kd)
        except Exception:
            return False
        return True

    def kfp(self, ke: np.ndarray) -> np.ndarray:
        return np.bincount(self.kfp_row, weights=ke.ravel()[self.kfp_src], minlength=self.nf)

    def kpp(self, ke: np.ndarray) -> float:
        return float(ke.ravel()[self.kpp_src].sum())


# ----------------------------------------------------------------------------------------------
# cache
# ----------------------------------------------------------------------------------------------
_CACHE: "OrderedDict[str, ArmResult]" = OrderedDict()
_CACHE_MAX = 128
_CACHE_LOCK = threading.Lock()


def clear_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


# ----------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------
class ArmModel:
    """Large-deflection planar beam model of one arm. See the module docstring.

    nodes      (n,2) centre-line polyline in the arm plane, ~1 mm spacing, n >= 2
    t          in-plane thickness (bending direction): scalar, per element (n-1) or per node (n)
    b          width (extrusion direction): scalar, per element or per node
    E          Young's modulus used for bending and stretching (MPa)
    G          shear modulus (MPa). None -> Euler-Bernoulli (no shear deformation)
    groove     None or {"w": width, "d": depth} wire groove on one face, all along the arm
    clamped    node indices that are fully fixed (bows: [0, n-1])
    load_node  index of the node pushed by the scalp (default: last node)
    load_dir   direction (dx, dy) in which the scalp pushes that node; normalised internally
    """

    def __init__(self, nodes, t, b, E, G=None, groove: Optional[Mapping[str, float]] = None,
                 clamped: Sequence[int] = (0,), load_node: Optional[int] = None,
                 load_dir: Sequence[float] = (0.0, -1.0)):
        x = np.array(nodes, dtype=float)
        if x.ndim != 2 or x.shape[1] != 2 or x.shape[0] < 2:
            raise ValueError("nodes must be an (n,2) array with n >= 2")
        if not np.all(np.isfinite(x)):
            raise ValueError("nodes contain non-finite values")
        n = x.shape[0]
        ne = n - 1
        self.nodes = x
        self.n = n
        self.ne = ne
        d0 = x[1:] - x[:-1]
        self.L0 = np.hypot(d0[:, 0], d0[:, 1])
        if np.any(self.L0 <= 1e-9):
            raise ValueError("nodes contain repeated points (zero-length element)")
        self.length = float(self.L0.sum())
        self.c0 = d0[:, 0] / self.L0
        self.s0 = d0[:, 1] / self.L0
        self.d0 = d0

        self.t = self._per_element(t, "t")
        self.b = self._per_element(b, "b")
        self.groove = dict(groove) if groove else None
        self.section = section_properties(self.b, self.t, self.groove)

        self.E = float(E)
        if not np.isfinite(self.E) or self.E <= 0:
            raise ValueError("E must be > 0")
        self.G = None if G is None else float(G)
        if self.G is not None and (not np.isfinite(self.G) or self.G <= 0):
            raise ValueError("G must be > 0 or None")

        self.clamped = sorted({int(i) % n for i in clamped})
        if not self.clamped:
            raise ValueError("at least one clamped node is required")
        self.load_node = int(n - 1 if load_node is None else load_node) % n
        if self.load_node in self.clamped:
            raise ValueError("load_node must not be a clamped node")
        ld = np.array(load_dir, dtype=float).ravel()
        nrm = float(np.hypot(*ld)) if ld.shape == (2,) else 0.0
        if not np.isfinite(nrm) or nrm <= 0:
            raise ValueError("load_dir must be a non-zero 2-vector")
        self.load_dir = (float(ld[0] / nrm), float(ld[1] / nrm))

        # ---- unit-modulus element constants (E = 1; G -> G/E) ----
        area = np.broadcast_to(np.asarray(self.section.area, dtype=float), (ne,)).copy()
        inertia = np.broadcast_to(np.asarray(self.section.I, dtype=float), (ne,)).copy()
        self._cmax = np.broadcast_to(np.asarray(self.section.c_max, dtype=float), (ne,)).copy()
        self._EA_L = area / self.L0
        self._EI = inertia
        if self.G is None:
            phi = np.zeros(ne)
        else:
            g_rel = self.G / self.E
            phi = 12.0 * inertia / (_SHEAR_FACTOR * g_rel * area * self.L0 ** 2)
        self._k11 = inertia * (4.0 + phi) / (self.L0 * (1.0 + phi))
        self._k12 = inertia * (2.0 - phi) / (self.L0 * (1.0 + phi))

        # ---- DOF bookkeeping ----
        idx = np.arange(ne)
        self._edof = np.stack([3 * idx, 3 * idx + 1, 3 * idx + 2,
                               3 * idx + 3, 3 * idx + 4, 3 * idx + 5], axis=1)
        self._fixed = np.array([3 * c + j for c in self.clamped for j in range(3)], dtype=np.int64)
        self._pdof = 3 * self.load_node
        self._asm_free = _Assembler(n, self._edof, self._fixed, None)
        self._asm_disp = _Assembler(n, self._edof, self._fixed, self._pdof)
        w = np.ones(3 * n)
        w[2::3] = 1.0 / self.length          # moments -> force units for norms
        self._w = w
        self._wq = np.array([1.0, 1.0, 1.0 / self.length] * 2)
        self._f_ref = float(np.max(inertia)) / self.length ** 2   # force scale (unit modulus)
        # round-off floor of a nodal force: axial stiffness times the rounding error of a coordinate
        extent = max(self.length, float(np.max(np.abs(x))))
        self._atol = max(256.0 * np.finfo(float).eps * float(np.max(self._EA_L)) * extent,
                         1e-12 * self._f_ref)
        self._key_cache: Optional[str] = None

    # -- small utilities -----------------------------------------------------------------------
    def _per_element(self, v, name: str) -> np.ndarray:
        a = np.asarray(v, dtype=float)
        if a.ndim == 0:
            out = np.full(self.ne, float(a))
        elif a.shape == (self.ne,):
            out = a.copy()
        elif a.shape == (self.n,):
            out = 0.5 * (a[1:] + a[:-1])
        else:
            raise ValueError(f"{name} must be a scalar, per element ({self.ne}) or per node ({self.n})")
        if not np.all(np.isfinite(out)) or np.any(out <= 0):
            raise ValueError(f"{name} must be finite and > 0")
        return out

    def geometry_key(self) -> str:
        """Digest of everything that determines the unit-modulus solution."""
        if self._key_cache is None:
            h = hashlib.blake2b(digest_size=16)
            for a in (self.nodes, self.t, self.b):
                h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
            g = self.groove or {}
            meta = (float(g.get("w", 0.0) or 0.0), float(g.get("d", 0.0) or 0.0),
                    tuple(self.clamped), self.load_node,
                    round(self.load_dir[0], 12), round(self.load_dir[1], 12),
                    None if self.G is None else round(self.G / self.E, 12), HAVE_BANDED)
            h.update(repr(meta).encode())
            self._key_cache = h.hexdigest()
        return self._key_cache

    # -- element state -------------------------------------------------------------------------
    def _elements(self, u: np.ndarray, alpha_ref: np.ndarray, want_k: bool = True):
        """Element end forces q (ne,6), tangent ke (ne,6,6) and state for the DOF vector u.

        DOFs at the load node are (a, p, theta): a along load_dir, p along (-dy, dx)."""
        U = u.reshape(self.n, 3)
        ux = U[:, 0].copy()
        uy = U[:, 1].copy()
        th = U[:, 2]
        k = self.load_node
        dx, dy = self.load_dir
        a, p = U[k, 0], U[k, 1]
        ux[k] = dx * a - dy * p
        uy[k] = dy * a + dx * p

        ex = self.d0[:, 0] + ux[1:] - ux[:-1]
        ey = self.d0[:, 1] + uy[1:] - uy[:-1]
        l = np.sqrt(ex * ex + ey * ey)
        c = ex / l
        s = ey / l
        alpha = np.arctan2(self.c0 * s - self.s0 * c, self.c0 * c + self.s0 * s)
        alpha = alpha + _TWO_PI * np.round((alpha_ref - alpha) / _TWO_PI)
        L0 = self.L0
        ul = (l * l - L0 * L0) / (l + L0)
        N = self._EA_L * ul
        t1 = th[:-1] - alpha
        t2 = th[1:] - alpha
        M1 = self._k11 * t1 + self._k12 * t2
        M2 = self._k12 * t1 + self._k11 * t2
        V = (M1 + M2) / l

        ne = self.ne
        q = np.empty((ne, 6))
        q[:, 0] = -N * c - V * s
        q[:, 1] = -N * s + V * c
        q[:, 2] = M1
        q[:, 3] = -q[:, 0]
        q[:, 4] = -q[:, 1]
        q[:, 5] = M2

        ke = None
        if want_k:
            zero = np.zeros(ne)
            r = np.stack([-c, -s, zero, c, s, zero], axis=1)
            z = np.stack([s, -c, zero, -s, c, zero], axis=1)
            zl = z / l[:, None]
            b2 = -zl
            b3 = -zl.copy()
            b2[:, 2] += 1.0
            b3[:, 5] += 1.0
            # material part: B^T C B
            ke = (self._EA_L[:, None, None] * (r[:, :, None] * r[:, None, :])
                  + self._k11[:, None, None] * (b2[:, :, None] * b2[:, None, :]
                                               + b3[:, :, None] * b3[:, None, :]))
            o23 = b2[:, :, None] * b3[:, None, :]
            ke += self._k12[:, None, None] * (o23 + o23.transpose(0, 2, 1))
            # geometric part
            ke += (N / l)[:, None, None] * (z[:, :, None] * z[:, None, :])
            orz = r[:, :, None] * z[:, None, :]
            ke += (V / l)[:, None, None] * (orz + orz.transpose(0, 2, 1))

        # rotate the load node's translations into (a, p) for the (at most two) elements at it
        for e, o in ((k - 1, 3), (k, 0)):
            if 0 <= e < ne:
                qx, qy = q[e, o], q[e, o + 1]
                q[e, o] = dx * qx + dy * qy
                q[e, o + 1] = -dy * qx + dx * qy
                if want_k:
                    m = ke[e]
                    cx = m[:, o].copy()
                    cy = m[:, o + 1].copy()
                    m[:, o] = dx * cx + dy * cy
                    m[:, o + 1] = -dy * cx + dx * cy
                    rx = m[o, :].copy()
                    ry = m[o + 1, :].copy()
                    m[o, :] = dx * rx + dy * ry
                    m[o + 1, :] = -dy * rx + dx * ry
        state = (ux, uy, alpha, ul, N, M1, M2)
        return q, ke, state

    # -- Newton --------------------------------------------------------------------------------
    def _newton(self, u, asm: _Assembler, fext, alpha_ref, max_iter: int = 16,
                rtol: float = 1e-8):
        """Equilibrium iterations on the free DOFs of ``asm`` starting from u (prescribed values
        already set). Returns (ok, u, q, ke, state, gfull, iterations)."""
        free = asm.free
        wf = self._w[free]
        atol = self._atol
        with np.errstate(all="ignore"):
            q, ke, st = self._elements(u, alpha_ref)
            g = asm.internal(q)
            rf = g[free] if fext is None else g[free] - fext[free]
            norm = float(np.max(np.abs(rf * wf))) if len(rf) else 0.0
            its = 0
            while True:
                if not np.isfinite(norm):
                    return False, u, q, ke, st, g, its
                fscale = float(np.max(np.abs(q) * self._wq))
                if fext is not None:
                    fscale = max(fscale, float(np.max(np.abs(fext) * self._w)))
                if norm <= rtol * fscale + atol:
                    return True, u, q, ke, st, g, its
                if its >= max_iter:
                    return False, u, q, ke, st, g, its
                du = asm.solve(ke, -rf)
                if du is None:
                    return False, u, q, ke, st, g, its
                its += 1
                step = 1.0
                best = None
                for _ in range(6):                       # backtracking line search
                    u2 = u.copy()
                    u2[free] += step * du
                    q2, ke2, st2 = self._elements(u2, alpha_ref)
                    g2 = asm.internal(q2)
                    rf2 = g2[free] if fext is None else g2[free] - fext[free]
                    n2 = float(np.max(np.abs(rf2 * wf)))
                    if np.isfinite(n2) and (best is None or n2 < best[0]):
                        best = (n2, u2, q2, ke2, st2, g2, rf2)
                    if np.isfinite(n2) and n2 < norm:
                        break
                    step *= 0.5
                if best is None:
                    return False, u, q, ke, st, g, its
                norm, u, q, ke, st, g, rf = best

    # -- drivers -------------------------------------------------------------------------------
    def _preload(self, fext: np.ndarray, increments: int = 8):
        """Load control: ramp dead nodal loads fext (unit-modulus units) with the load node free.
        Returns (ok, u, alpha_ref, iterations)."""
        asm = self._asm_free
        free = asm.free
        u = np.zeros(3 * self.n)
        alpha_ref = np.zeros(self.ne)
        lam, inc, total_its = 0.0, 1.0 / max(1, increments), 0
        min_inc = inc / 4096.0
        _, ke, _ = self._elements(u, alpha_ref)        # tangent at the last converged state
        while lam < 1.0 - 1e-12:
            step = min(inc, 1.0 - lam)
            # Tangent predictor. Without it Newton starts each increment from the previous
            # equilibrium, where the residual is tiny; the full first step is correct but raises
            # the residual (finite rotations stretch the stiff axial mode), so the residual-based
            # line search rejects it and the solve crawls (seconds per call instead of ms).
            trial = u.copy()
            du = asm.solve(ke, step * fext[free])
            if du is not None:
                trial[free] += du
            ok, u2, q, ke2, st, g, its = self._newton(trial, asm, (lam + step) * fext, alpha_ref)
            total_its += its
            if ok:
                u, alpha_ref, lam, ke = u2, st[2], lam + step, ke2
                inc = min(inc * 1.5, 1.0 / max(1, increments))
            else:
                inc = step / 2.0
                if inc < min_inc:
                    return False, u, alpha_ref, total_its
        return True, u, alpha_ref, total_its

    def _run_unit(self, delta_max: float, steps: int, fext: Optional[np.ndarray] = None,
                  preload_increments: int = 8) -> ArmResult:
        """Displacement-controlled solve with unit modulus. ``fext`` (optional) is a constant
        dead-load vector applied before the push (used by the coupon calibration)."""
        n, ne = self.n, self.ne
        steps = max(1, int(steps))
        delta_max = float(delta_max)
        targets = np.linspace(0.0, max(delta_max, 0.0), steps + 1)
        asm = self._asm_disp
        free, pdof = asm.free, asm.pdof
        message, converged, total_its = "", True, 0

        u = np.zeros(3 * n)
        alpha_ref = np.zeros(ne)
        if fext is not None:
            ok, u, alpha_ref, its = self._preload(fext, preload_increments)
            total_its += its
            if not ok:
                converged, message = False, "dead-load (self-weight) pre-step did not converge"
        a0 = float(u[pdof])
        u_ref = u.copy()

        rec_d, rec_f, rec_u, rec_strain, rec_ax, rec_n, rec_m = [], [], [], [], [], [], []
        rec_stable = []

        def record(delta, state, g, ke_now):
            rec_stable.append(asm.is_stable(ke_now))
            ux, uy, alpha, ul, N, M1, M2 = state
            f = float(g[pdof]) - (0.0 if fext is None else float(fext[pdof]))
            disp = np.stack([ux, uy, u.reshape(n, 3)[:, 2]], axis=1)
            if fext is not None:                      # report motion relative to the preloaded state
                ur = u_ref.reshape(n, 3)
                kx = self.load_dir[0] * ur[self.load_node, 0] - self.load_dir[1] * ur[self.load_node, 1]
                ky = self.load_dir[1] * ur[self.load_node, 0] + self.load_dir[0] * ur[self.load_node, 1]
                ref = ur.copy()
                ref[self.load_node, 0], ref[self.load_node, 1] = kx, ky
                disp = disp - ref
            eps_ax = ul / self.L0
            kap = np.maximum(np.abs(M1), np.abs(M2)) / self._EI
            rec_d.append(delta)
            rec_f.append(f)
            rec_u.append(disp)
            rec_strain.append(np.abs(eps_ax) + self._cmax * kap)
            rec_ax.append(eps_ax)
            rec_n.append(N.copy())
            rec_m.append(np.stack([M1, M2], axis=1))

        # state at delta = 0 (also gives the initial stiffness and the first predictor)
        ok, u, q, ke, st, g, its = self._newton(u, asm, fext, alpha_ref)
        total_its += its
        if not ok:
            converged = False
            message = message or "initial state did not converge"
        alpha_ref = st[2]
        record(0.0, st, g, ke)
        dudd = asm.solve(ke, -asm.kfp(ke))
        if dudd is None:
            k0 = float("nan")
            converged, message = False, message or "singular stiffness at the initial state"
            dudd = np.zeros(asm.nf)
        else:
            k0 = asm.kpp(ke) + float(asm.kfp(ke) @ dudd)

        if converged and delta_max > 0.0:
            h_nom = targets[1] - targets[0]
            min_inc = h_nom / 1024.0
            cur = 0.0
            for target in targets[1:]:
                inc = target - cur
                failed = False
                while cur < target - 1e-12 * max(1.0, delta_max):
                    step = min(inc, target - cur)
                    trial = u.copy()
                    trial[free] += step * dudd                  # tangent predictor
                    trial[pdof] = a0 + cur + step
                    ok, u2, q, ke2, st, g, its = self._newton(trial, asm, fext, alpha_ref)
                    total_its += its
                    if ok:
                        d_new = asm.solve(ke2, -asm.kfp(ke2))
                        if d_new is None:
                            ok = False
                    if ok:
                        ke = ke2
                        u, cur, alpha_ref, dudd = u2, cur + step, st[2], d_new
                        inc = max(inc, min(2.0 * step, h_nom))
                    else:
                        inc = step / 2.0
                        if inc < min_inc:
                            failed = True
                            break
                if failed:
                    converged = False
                    message = (f"Newton iteration failed to converge beyond a deflection of "
                               f"{cur:.3f} mm (requested {delta_max:.3f} mm); the arm may be "
                               f"snapping through or folding. Results are valid up to "
                               f"{rec_d[-1]:.3f} mm.")
                    break
                record(float(target), st, g, ke)

        stable = np.array(rec_stable, dtype=bool)
        if not stable.all():
            note = (f"Unstable equilibrium from a deflection of "
                    f"{rec_d[int(np.flatnonzero(~stable)[0])]:.2f} mm: the arm can buckle sideways "
                    f"or snap through there; forces beyond it are an upper bound.")
            message = note if converged else f"{message} {note}".strip()
        return ArmResult(delta=np.array(rec_d), force=np.array(rec_f), k0=float(k0), stable=stable,
                         converged=converged, message=message, nodes=self.nodes.copy(),
                         disp=np.array(rec_u), strain=np.array(rec_strain),
                         axial_strain=np.array(rec_ax), axial_force=np.array(rec_n),
                         moment=np.array(rec_m), load_node=self.load_node,
                         load_dir=self.load_dir, iterations=total_its, E=1.0)

    # -- public --------------------------------------------------------------------------------
    def solve(self, delta_max: float = 20.0, steps: int = 40, use_cache: bool = True) -> ArmResult:
        """Push the load node 0 .. delta_max along load_dir in ``steps`` equal increments.

        Never raises on non-convergence: check ``result.converged`` / ``result.message``."""
        key = None
        unit = None
        if use_cache:
            key = f"{self.geometry_key()}|{float(delta_max)!r}|{int(steps)}"
            with _CACHE_LOCK:
                unit = _CACHE.get(key)
                if unit is not None:
                    _CACHE.move_to_end(key)
        if unit is None:
            try:
                unit = self._run_unit(delta_max, steps)
            except Exception as exc:  # defensive: the contract is "never raise"
                unit = self._failed_result(f"solver error: {exc!r}")
            if use_cache:
                with _CACHE_LOCK:
                    _CACHE[key] = unit
                    while len(_CACHE) > _CACHE_MAX:
                        _CACHE.popitem(last=False)
        return unit.scaled(self.E)

    def linear_stiffness(self) -> float:
        """Small-deflection stiffness (N/mm) along load_dir; one linear solve, no stepping."""
        u = np.zeros(3 * self.n)
        _, ke, _ = self._elements(u, np.zeros(self.ne))
        asm = self._asm_disp
        kfp = asm.kfp(ke)
        x = asm.solve(ke, -kfp)
        if x is None:
            return float("nan")
        return self.E * (asm.kpp(ke) + float(kfp @ x))

    def _failed_result(self, message: str) -> ArmResult:
        n, ne = self.n, self.ne
        return ArmResult(delta=np.zeros(1), force=np.zeros(1), k0=float("nan"), converged=False,
                         message=message, nodes=self.nodes.copy(), disp=np.zeros((1, n, 3)),
                         strain=np.zeros((1, ne)), axial_strain=np.zeros((1, ne)),
                         axial_force=np.zeros((1, ne)), moment=np.zeros((1, ne, 2)),
                         load_node=self.load_node, load_dir=self.load_dir, E=1.0)


# ----------------------------------------------------------------------------------------------
# straight cantilever under dead loads (used by the coupon calibration)
# ----------------------------------------------------------------------------------------------
def cantilever_tip_deflection(length: float, t: float, b: float, E: float, tip_force: float,
                              weight_per_length: float = 0.0, groove=None, n_el: int = 60):
    """Large-deflection tip deflection of a horizontal straight cantilever.

    ``tip_force`` (N) hangs from the tip and ``weight_per_length`` (N/mm) is the strip's own
    weight; both act straight down and keep their direction. Returns (down, back, ok):
    the downward tip deflection (mm), the horizontal pull-back of the tip toward the clamp (mm)
    and a convergence flag.
    """
    n_el = max(4, int(n_el))
    xs = np.linspace(0.0, float(length), n_el + 1)
    m = ArmModel(np.column_stack([xs, np.zeros_like(xs)]), t, b, E, groove=groove,
                 clamped=[0], load_node=n_el, load_dir=(0.0, -1.0))
    fext = np.zeros(3 * m.n)
    # nodal dead loads in the solver's unit-modulus system (forces / E); at the load node the
    # translational DOFs are (a, p) with a along load_dir = straight down.
    w_node = np.zeros(m.n)
    w_node[:-1] += 0.5 * m.L0 * weight_per_length
    w_node[1:] += 0.5 * m.L0 * weight_per_length
    fext[1::3] = -w_node / m.E
    k = m.load_node
    fext[3 * k + 1] = 0.0
    fext[3 * k] = (w_node[k] + float(tip_force)) / m.E
    ok, u, _, _ = m._preload(fext, increments=12)
    U = u.reshape(m.n, 3)
    # with load_dir = (0,-1): a = downward travel, p = travel along +x
    return float(U[k, 0]), float(-U[k, 1]), bool(ok)
