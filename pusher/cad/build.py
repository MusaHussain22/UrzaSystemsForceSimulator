"""CAD back-end: PartSpec (docs/SPEC.md section 3) -> CadQuery / OCP solids.

Public API
----------
build_part(spec)                    -> cadquery.Shape (Solid or Compound of solids), part-local coords
build_part_with_report(spec)        -> (shape, report)   report = list of per-feature dicts (volumes, warnings, seconds)
build_hub(spec)                     -> cadquery.Shape for kind == "hub"
hub_top_surface(spec)               -> HeightSurface (the fitted top surface; .z(x, y), .to_occ())
place(shape, placement)             -> shape moved to world coordinates
build_all(specs, progress=None)     -> {name: local shape}, cached by geometry hash
get_shape(spec)                     -> cached local shape of one spec
geometry_key(spec), clear_cache(), cache_info()
export_step_assembly(specs, path, extra_shapes=None, ...)
export_step_parts(specs, out_dir)   -> [paths]
export_stl_parts(specs, out_dir, tol=0.05) -> [paths]
tessellate(spec_or_shape, tol=0.15, ang=0.3) -> (float32 (n,3), uint32 (m,3))
mesh_payload(specs)                 -> [ {name, kind, role, placement, n_vertices, n_triangles,
                                          vertices_b64, triangles_b64} ]
volume_mm3(shape), bbox(shape), interference(a_world, b_world), is_valid(shape), solids_of(shape)

All sketch points are constructed explicitly in 3D with the SPEC 3.1 mapping
    XY: (a, b, offset)  normal +Z
    XZ: (a, offset, b)  normal +Y
    YZ: (offset, a, b)  normal +X
so nothing depends on CadQuery's named-plane conventions.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import struct
import threading
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .no_vtk import install_if_needed as _skip_blocked_vtk

_skip_blocked_vtk()
import cadquery as cq  # noqa: E402
from OCP.Bnd import Bnd_Box
from OCP.BOPAlgo import BOPAlgo_PaveFiller
from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_Copy,
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeRevol
from OCP.BRepTools import BRepTools
from OCP.GC import GC_MakeArcOfCircle
from OCP.Geom import Geom_BSplineSurface
from OCP.GeomAPI import GeomAPI_Interpolate
from OCP.GProp import GProp_GProps
from OCP.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Circ, gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec
from OCP.Interface import Interface_Static
from OCP.ShapeFix import ShapeFix_Shape
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.Standard import Standard_Failure
from OCP.TColgp import TColgp_Array2OfPnt, TColgp_HArray1OfPnt
from OCP.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Shape
from OCP.TopTools import TopTools_ListOfShape

__all__ = [
    "CadBuildError",
    "HeightSurface",
    "bbox",
    "build_all",
    "build_hub",
    "build_part",
    "build_part_with_report",
    "cache_info",
    "clear_cache",
    "export_step_assembly",
    "export_step_parts",
    "export_stl_parts",
    "fit_height_surface",
    "geometry_key",
    "get_shape",
    "hub_surfaces",
    "hub_top_surface",
    "hub_under_surface",
    "report_warnings",
    "assembly_interference",
    "interference",
    "interference_detail",
    "min_distance",
    "is_valid",
    "mesh_payload",
    "place",
    "solids_of",
    "tessellate",
    "volume_mm3",
]

# ----------------------------------------------------------------------------------------------
# constants
# ----------------------------------------------------------------------------------------------
PT_TOL = 1e-7           # two sketch points closer than this are the same point
CLOSE_TOL = 1e-6        # loop end-to-start gap that is silently snapped
FUZZY = 2e-4            # default fuzzy tolerance for booleans (mm). Spec coordinates are rounded to 1e-4 mm,
                        # so faces meant to be coincident are up to ~1.5e-4 apart; a smaller value leaves slivers.
FUZZY_RETRY = (1e-3, 2e-5, 0.0)   # tried in turn if a boolean fails / is invalid / fails the volume check
AXIS_SNAP = 2e-3        # mm: revolve-profile points this close to the axis are put exactly on it
VERIFY_ABS = 0.01       # mm^3: volume-identity check, absolute floor
VERIFY_REL = 2e-5       # ... and relative part (of the larger operand)
VOL_EPS = 1e-6          # mm^3: below this a volume counts as empty / unchanged
VOL_REL_EPS = 1e-7      # relative accuracy asked of the volume integration
HUB_FIT_TOL = 0.10      # mm: accepted deviation of a fitted hub surface from the grid points inside the outline
HUB_FIT_TOL_MAX = 0.15  # mm: hard limit of the contract; above it the build warns
_COARSE_SPACING = 6.0   # mm: knot spacings at or above this give a light surface
_PAD_WEIGHT = 0.05      # least-squares weight of extrapolated (padding) samples
ROLE_COLORS = {"flex": (0.95, 0.55, 0.15), "rigid": (0.70, 0.72, 0.75)}


# what a failing OCC call / bad input looks like; programming errors (TypeError, ...) are not swallowed
_GEOM_ERRORS = (Standard_Failure, RuntimeError, ValueError, ArithmeticError, KeyError, IndexError)


class CadBuildError(RuntimeError):
    """A part could not be built. ``part`` / ``feature`` name the offender."""

    def __init__(self, part: str, feature: Optional[str], message: str):
        self.part = part
        self.feature = feature
        where = f"part '{part}'" + (f", feature '{feature}'" if feature else "")
        super().__init__(f"{where}: {message}")


# ----------------------------------------------------------------------------------------------
# small OCC helpers
# ----------------------------------------------------------------------------------------------
def _wrapped(shape) -> TopoDS_Shape:
    return shape.wrapped if isinstance(shape, cq.Shape) else shape


def _all_faces_analytic(shape: TopoDS_Shape) -> bool:
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_Cone, GeomAbs_Cylinder, GeomAbs_Plane, GeomAbs_Sphere, GeomAbs_Torus

    ok = (GeomAbs_Plane, GeomAbs_Cylinder, GeomAbs_Cone, GeomAbs_Sphere, GeomAbs_Torus)
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        if BRepAdaptor_Surface(TopoDS.Face_s(exp.Current())).GetType() not in ok:
            return False
        exp.Next()
    return True


def _volume_one(shape: TopoDS_Shape, eps: float) -> float:
    # volume does not depend on where the shape is: integrate in the coordinates it was built in
    if not shape.Location().IsIdentity():
        shape = shape.Located(TopLoc_Location())
    props = GProp_GProps()
    if _all_faces_analytic(shape):
        BRepGProp.VolumeProperties_s(shape, props)
        return float(props.Mass())
    try:
        BRepGProp.VolumePropertiesGK_s(shape, props, float(eps), False, True, False, False, False)
    except _GEOM_ERRORS:  # pragma: no cover - defensive
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, props)
    return float(props.Mass())


def volume_mm3(shape, eps: float = VOL_REL_EPS) -> float:
    """Volume of a shape (mm^3), accurate to about 1e-6 relative.

    * Shapes with free-form faces (extruded splines, B-spline surfaces): adaptive Gauss-Kronrod. OCC's
      plain quadrature is ~5 % off for the arms (it does not follow the knots of an extruded spline),
      which would make every volume check in this module meaningless.
    * Shapes made only of planes, cylinders, cones, spheres and tori: the plain quadrature, which is
      accurate for them. Gauss-Kronrod must not be used there: on an obliquely placed polyhedral block
      it runs for tens of seconds.
    * Each solid is integrated with its location stripped (in the coordinates it was built in), for the
      same reason."""
    w = _wrapped(shape)
    sols = solids_of(w)
    if not sols:
        return _volume_one(w, eps)
    return float(sum(_volume_one(sol, eps) for sol in sols))


def centre_of_mass(shape) -> Tuple[float, float, float]:
    """Centre of volume (OCC's plain quadrature: exact for polyhedra, within a few percent of the part
    size for spline-sided parts - good enough to say where something is)."""
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(_wrapped(shape), props)
    c = props.CentreOfMass()
    return (c.X(), c.Y(), c.Z())


def bbox(shape) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Tight axis-aligned bounding box ((xmin, ymin, zmin), (xmax, ymax, zmax)) from the exact geometry."""
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(_wrapped(shape), box, False, False)
    if box.IsVoid():
        raise ValueError("bbox of an empty shape")
    xmin, ymin, zmin, xmax, ymax, zmax = box.Get()
    return (xmin, ymin, zmin), (xmax, ymax, zmax)


def is_valid(shape) -> bool:
    return bool(BRepCheck_Analyzer(_wrapped(shape)).IsValid())


def solids_of(shape) -> List[TopoDS_Shape]:
    out = []
    exp = TopExp_Explorer(_wrapped(shape), TopAbs_SOLID)
    while exp.More():
        out.append(exp.Current())
        exp.Next()
    return out


def _pack_solids(solids: Sequence[TopoDS_Shape]) -> TopoDS_Shape:
    """One solid -> that solid; several -> a compound of them."""
    if len(solids) == 1:
        return solids[0]
    comp = TopoDS_Compound()
    builder = BRep_Builder()
    builder.MakeCompound(comp)
    for s in solids:
        builder.Add(comp, s)
    return comp


def _to_cq(shape: TopoDS_Shape) -> cq.Shape:
    return cq.Shape.cast(shape)


def _orient_solid(shape: TopoDS_Shape) -> TopoDS_Shape:
    """Make sure a freshly swept closed solid has outward normals (positive volume)."""
    if volume_mm3(shape) < 0:
        try:
            for s in solids_of(shape):
                BRepLib.OrientClosedSolid_s(TopoDS.Solid_s(s))
        except _GEOM_ERRORS:  # pragma: no cover - defensive
            pass
        if volume_mm3(shape) < 0:
            shape = shape.Reversed()
    return shape


def _boolean(op: str, base: TopoDS_Shape, tools: Sequence[TopoDS_Shape], fuzzy: float) -> TopoDS_Shape:
    """op in {'add', 'cut', 'common'}; all tools are applied in one general-fuse run."""
    args = TopTools_ListOfShape()
    args.Append(base)
    tls = TopTools_ListOfShape()
    for t in tools:
        tls.Append(t)
    algo = {"add": BRepAlgoAPI_Fuse, "cut": BRepAlgoAPI_Cut, "common": BRepAlgoAPI_Common}[op]()
    algo.SetArguments(args)
    algo.SetTools(tls)
    if fuzzy > 0:
        algo.SetFuzzyValue(fuzzy)
    algo.SetNonDestructive(True)
    algo.SetRunParallel(True)
    algo.Build()
    if not algo.IsDone():
        raise RuntimeError("OCC boolean reported an error")
    return algo.Shape()


def _boolean_with_common(
    op: str, base: TopoDS_Shape, tools: Sequence[TopoDS_Shape], fuzzy: float
) -> Tuple[TopoDS_Shape, TopoDS_Shape]:
    """(base op tools, base & tools) from one intersection pass (shared pave filler): the common costs
    only its own build step instead of a second full boolean."""
    every = TopTools_ListOfShape()
    every.Append(base)
    for t in tools:
        every.Append(t)
    pf = BOPAlgo_PaveFiller()
    pf.SetArguments(every)
    if fuzzy > 0:
        pf.SetFuzzyValue(fuzzy)
    pf.SetNonDestructive(True)
    pf.SetRunParallel(True)
    pf.Perform()
    if pf.HasErrors():
        raise RuntimeError("OCC intersection (pave filler) reported an error")
    out = []
    for kind in (op, "common"):
        args = TopTools_ListOfShape()
        args.Append(base)
        tls = TopTools_ListOfShape()
        for t in tools:
            tls.Append(t)
        algo = {"add": BRepAlgoAPI_Fuse, "cut": BRepAlgoAPI_Cut, "common": BRepAlgoAPI_Common}[kind](pf)
        algo.SetArguments(args)
        algo.SetTools(tls)
        algo.SetRunParallel(True)
        algo.Build()
        if not algo.IsDone():
            raise RuntimeError("OCC boolean reported an error")
        out.append(algo.Shape())
    return out[0], out[1]


def _valid_solids(res: TopoDS_Shape, check: bool = True) -> Optional[TopoDS_Shape]:
    """Solids of a boolean result packed into one shape, repaired with ShapeFix if needed.
    None if there are solids but they cannot be made valid; the (empty) input if there are none."""
    sols = solids_of(res)
    if not sols:
        return res
    packed = _pack_solids(sols)
    if not check or is_valid(packed):
        return packed
    try:
        fixer = ShapeFix_Shape(packed)
        fixer.Perform()
        fsols = solids_of(fixer.Shape())
        if fsols:
            fixed = _pack_solids(fsols)
            if is_valid(fixed):
                return fixed
    except _GEOM_ERRORS:
        pass
    return None


def _robust_boolean(op: str, base: TopoDS_Shape, tools: Sequence[TopoDS_Shape]) -> TopoDS_Shape:
    """Boolean with validity check and a few retries (other fuzzy values, then ShapeFix). No volume check;
    use _verified_boolean where the operand volumes are known.

    Returns a solid / compound of solids. Raises RuntimeError with a short reason on failure."""
    last = "unknown failure"
    for fz in (FUZZY,) + FUZZY_RETRY:
        try:
            res = _boolean(op, base, tools, fz)
        except _GEOM_ERRORS as exc:  # OCC raises Standard_Failure subclasses
            last = f"boolean failed ({type(exc).__name__}: {exc})"
            continue
        ok = _valid_solids(res)
        if ok is not None:
            return ok
        last = f"boolean result is not a valid solid (fuzzy={fz:g})"
    raise RuntimeError(last)


def _boxes_disjoint(shapes: Sequence[TopoDS_Shape], gap: float = 1e-3) -> bool:
    boxes = [bbox(t) for t in shapes]
    for i in range(len(boxes)):
        (a0, a1) = boxes[i]
        for j in range(i + 1, len(boxes)):
            (b0, b1) = boxes[j]
            if all(a0[k] <= b1[k] + gap and b0[k] <= a1[k] + gap for k in range(3)):
                return False
    return True


def _union_volume(tools: Sequence[TopoDS_Shape]) -> float:
    """Volume of the union of the tools (pattern copies may overlap each other)."""
    vols = [volume_mm3(t) for t in tools]
    if len(tools) == 1 or _boxes_disjoint(tools):
        return float(sum(vols))
    try:
        fused = _boolean("add", tools[0], tools[1:], FUZZY)
        return float(sum(volume_mm3(x) for x in solids_of(fused)))
    except _GEOM_ERRORS:  # pragma: no cover - defensive
        return float(sum(vols))


def _verify_tol(v_body: float, v_union: float, v_single: float) -> float:
    return max(VERIFY_ABS, min(0.2 * v_single, VERIFY_REL * max(v_body, v_union)))


def _verified_boolean(
    op: str,
    body: TopoDS_Shape,
    tools: Sequence[TopoDS_Shape],
    v_body: Optional[float] = None,
    tol: Optional[float] = None,
    check_valid: bool = True,
) -> Tuple[TopoDS_Shape, float, Dict[str, Any]]:
    """``body`` (+) or (-) the union of ``tools``, checked against a volume identity.

    A boolean that "succeeds" can still be wrong (a pattern copy dropped, a sliver solid left, material
    lost near almost-coincident faces). The result volume is therefore compared with
        V(body + T) = V(body) + V(T) - V(body & T)        V(body - T) = V(body) - V(body & T)
    where V(T) is computed from the tools alone and body & T is built alongside the result.
    Strategies are tried until one is valid and consistent: all tools in one run with each fuzzy value,
    then the tools one after another (each step checked on its own).

    Returns (shape, volume, info) with info = {fuzzy, strategy, expected, error, common}.
    An empty result (the cut removed everything) is returned as is with volume 0.
    Raises RuntimeError when nothing valid and consistent could be produced."""
    if op not in ("add", "cut"):
        raise ValueError(f"unknown op '{op}'")
    if v_body is None:
        v_body = volume_mm3(body)
    v_single = min(volume_mm3(t) for t in tools)
    v_union = _union_volume(tools)
    if tol is None:
        tol = _verify_tol(v_body, v_union, v_single)

    best: Optional[Tuple[float, float, float]] = None      # (|error|, volume, expected)
    last = "unknown failure"
    for fz in (FUZZY,) + FUZZY_RETRY:
        try:
            res, com = _boolean_with_common(op, body, tools, fz)
        except _GEOM_ERRORS as exc:
            last = f"boolean failed ({type(exc).__name__}: {exc})"
            continue
        ok = _valid_solids(res, check_valid)
        if ok is None:
            last = f"boolean result is not a valid solid (fuzzy={fz:g})"
            continue
        v = float(sum(volume_mm3(x) for x in solids_of(ok)))
        vc = float(sum(volume_mm3(x) for x in solids_of(com)))
        exp = v_body + v_union - vc if op == "add" else v_body - vc
        if abs(v - exp) <= tol:
            return ok, v, {"fuzzy": fz, "strategy": "all", "expected": exp, "error": v - exp, "common": vc}
        if best is None or abs(v - exp) < best[0]:
            best = (abs(v - exp), v, exp)
        last = (
            f"boolean result is inconsistent: volume {v:.4f} mm3 but {exp:.4f} mm3 expected "
            f"(body {v_body:.4f}, tool {v_union:.4f}, overlap {vc:.4f}, fuzzy {fz:g})"
        )
    if len(tools) > 1:
        try:
            cur, v_cur, worst, fzs = body, v_body, 0.0, set()
            for t in tools:
                cur, v_cur, info = _verified_boolean(op, cur, [t], v_cur, None, check_valid)
                worst = max(worst, abs(info["error"]))
                fzs.add(info["fuzzy"])
                if not solids_of(cur):
                    break
            return cur, v_cur, {"fuzzy": max(fzs), "strategy": "one-by-one", "expected": v_cur, "error": worst,
                                "common": None}
        except _GEOM_ERRORS as exc:
            last = f"{last}; one-by-one: {exc}"
    raise RuntimeError(last)


def _clean(shape: TopoDS_Shape) -> TopoDS_Shape:
    """Merge same-domain faces / collinear edges; keep the original if that changes or breaks anything."""
    try:
        v0 = volume_mm3(shape)
        n0 = len(solids_of(shape))
        uni = ShapeUpgrade_UnifySameDomain(shape, True, True, False)
        uni.Build()
        res = uni.Shape()
        sols = solids_of(res)
        if len(sols) != n0 or not sols:
            return shape
        res = _pack_solids(sols)
        if not is_valid(res):
            return shape
        if abs(volume_mm3(res) - v0) > 1e-6 * max(1.0, abs(v0)):
            return shape
        return res
    except _GEOM_ERRORS:  # pragma: no cover - defensive
        return shape


# ----------------------------------------------------------------------------------------------
# sketch planes and profiles
# ----------------------------------------------------------------------------------------------
class _Plane:
    """SPEC 3.1 sketch plane: explicit (a, b) -> part-local 3D mapping."""

    def __init__(self, name: str, offset: float):
        name = str(name).upper()
        self.offset = float(offset)
        if name == "XY":
            self.normal = (0.0, 0.0, 1.0)
            self.a_dir = (1.0, 0.0, 0.0)
            self._map = lambda a, b, o: (a, b, o)
        elif name == "XZ":
            self.normal = (0.0, 1.0, 0.0)
            self.a_dir = (1.0, 0.0, 0.0)
            self._map = lambda a, b, o: (a, o, b)
        elif name == "YZ":
            self.normal = (1.0, 0.0, 0.0)
            self.a_dir = (0.0, 1.0, 0.0)
            self._map = lambda a, b, o: (o, a, b)
        else:
            raise ValueError(f"unknown sketch plane '{name}' (expected XY, XZ or YZ)")
        self.name = name

    def xyz(self, ab) -> Tuple[float, float, float]:
        return self._map(float(ab[0]), float(ab[1]), self.offset)

    def pnt(self, ab) -> gp_Pnt:
        return gp_Pnt(*self.xyz(ab))

    def gp_pln(self) -> gp_Pln:
        # face normal == +plane normal (the in-plane parametrisation is irrelevant: points are explicit 3D)
        return gp_Pln(gp_Ax3(gp_Pnt(*self._map(0.0, 0.0, self.offset)), gp_Dir(*self.normal), gp_Dir(*self.a_dir)))


def _dist2(p, q) -> float:
    return math.hypot(float(p[0]) - float(q[0]), float(p[1]) - float(q[1]))


def _finite_pt(p, what: str):
    if len(p) != 2 or not all(math.isfinite(float(c)) for c in p):
        raise ValueError(f"{what}: bad sketch point {p!r}")
    return (float(p[0]), float(p[1]))


def _spline_edge(plane: _Plane, pts: List[Tuple[float, float]]):
    """Interpolating C2 cubic B-spline edge through pts (>= 2 distinct points)."""
    if len(pts) == 2:
        return BRepBuilderAPI_MakeEdge(plane.pnt(pts[0]), plane.pnt(pts[1])).Edge()
    periodic = _dist2(pts[0], pts[-1]) <= PT_TOL
    use = pts[:-1] if periodic else pts
    if periodic and len(use) < 3:
        raise ValueError("closed spline needs at least 3 distinct points")
    arr = TColgp_HArray1OfPnt(1, len(use))
    for i, p in enumerate(use):
        arr.SetValue(i + 1, plane.pnt(p))
    interp = GeomAPI_Interpolate(arr, periodic, 1e-9)
    interp.Perform()
    if not interp.IsDone():
        raise ValueError("spline interpolation failed")
    return BRepBuilderAPI_MakeEdge(interp.Curve()).Edge()


def _loop_wire(plane: _Plane, loop: Dict[str, Any], what: str):
    """Closed wire for one Loop (SPEC 3.2). Winding is irrelevant here (fixed when the face is made)."""
    if "circle" in loop:
        c = _finite_pt(loop["circle"]["c"], what)
        r = float(loop["circle"]["r"])
        if not (r > PT_TOL):
            raise ValueError(f"{what}: circle radius must be > 0 (got {r})")
        circ = gp_Circ(gp_Ax2(plane.pnt(c), gp_Dir(*plane.normal)), r)
        edge = BRepBuilderAPI_MakeEdge(circ).Edge()
        return BRepBuilderAPI_MakeWire(edge).Wire()

    start = _finite_pt(loop["start"], what)
    segs = list(loop.get("segs", []))
    if not segs:
        raise ValueError(f"{what}: loop has no segments")
    edges = []
    cur = start
    for k, seg in enumerate(segs):
        typ = seg.get("type", "line")
        last = k == len(segs) - 1
        if typ == "line":
            to = _finite_pt(seg["to"], what)
            if last and _dist2(to, start) <= CLOSE_TOL:
                to = start
            if _dist2(cur, to) <= PT_TOL:
                continue  # zero-length segment
            edges.append(BRepBuilderAPI_MakeEdge(plane.pnt(cur), plane.pnt(to)).Edge())
            cur = to
        elif typ == "arc":
            via = _finite_pt(seg["via"], what)
            to = _finite_pt(seg["to"], what)
            if last and _dist2(to, start) <= CLOSE_TOL:
                to = start
            if _dist2(cur, to) <= PT_TOL:
                raise ValueError(f"{what}: arc segment {k} starts and ends at the same point (use a circle loop)")
            # collinear via -> straight line
            cross = (via[0] - cur[0]) * (to[1] - cur[1]) - (via[1] - cur[1]) * (to[0] - cur[0])
            chord = _dist2(cur, to)
            if abs(cross) <= 1e-9 * max(1.0, chord * chord):
                edges.append(BRepBuilderAPI_MakeEdge(plane.pnt(cur), plane.pnt(to)).Edge())
            else:
                mk = GC_MakeArcOfCircle(plane.pnt(cur), plane.pnt(via), plane.pnt(to))
                if not mk.IsDone():
                    raise ValueError(f"{what}: could not build arc segment {k}")
                edges.append(BRepBuilderAPI_MakeEdge(mk.Value()).Edge())
            cur = to
        elif typ == "spline":
            pts = [cur]
            raw = [_finite_pt(p, what) for p in seg["pts"]]
            if last and raw and _dist2(raw[-1], start) <= CLOSE_TOL:
                raw[-1] = start
            for p in raw:
                # drop repeated fit points, but never the closing point of a periodic spline
                if _dist2(p, pts[-1]) > PT_TOL:
                    pts.append(p)
            if len(pts) < 2:
                continue
            edges.append(_spline_edge(plane, pts))
            cur = pts[-1]
        else:
            raise ValueError(f"{what}: unknown segment type '{typ}'")
    if _dist2(cur, start) > PT_TOL:
        # not closed as promised by the spec: close with a straight line (SVG 'closepath' behaviour)
        edges.append(BRepBuilderAPI_MakeEdge(plane.pnt(cur), plane.pnt(start)).Edge())
    if not edges:
        raise ValueError(f"{what}: loop is degenerate (no edges)")
    mw = BRepBuilderAPI_MakeWire()
    for e in edges:
        mw.Add(e)
        if not mw.IsDone():
            raise ValueError(f"{what}: could not chain the loop segments into a wire")
    wire = mw.Wire()
    if not BRep_Tool.IsClosed_s(wire):
        raise ValueError(f"{what}: loop is not closed")
    return wire


def _as_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Profile, or a bare Loop promoted to a Profile without holes."""
    if isinstance(profile, dict) and "outer" not in profile and ("start" in profile or "circle" in profile):
        return {"outer": profile, "holes": []}
    return profile


def _profile_face(plane: _Plane, profile: Dict[str, Any], what: str):
    """Planar face (outer loop minus holes) with normal = +plane normal, whatever the loop windings."""
    profile = _as_profile(profile)
    pln = plane.gp_pln()
    outer = _loop_wire(plane, profile["outer"], what + " outer loop")
    mk = BRepBuilderAPI_MakeFace(pln, outer, True)  # Inside=True: wire re-oriented so the face is finite
    if not mk.IsDone():
        raise ValueError(f"{what}: could not make a face from the outer loop")
    for i, hole in enumerate(profile.get("holes", []) or []):
        hw = _loop_wire(plane, hole, f"{what} hole {i}")
        hf = BRepBuilderAPI_MakeFace(pln, hw, True)
        if not hf.IsDone():
            raise ValueError(f"{what}: could not make hole {i}")
        # the hole's own finite face carries a correctly wound wire: reversed, it is a hole boundary
        mk.Add(TopoDS.Wire_s(BRepTools.OuterWire_s(hf.Face()).Reversed()))
    face = mk.Face()
    if not is_valid(face):
        raise ValueError(f"{what}: profile is not a valid face (self-intersecting loop, or a hole outside the outer loop?)")
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    if not (props.Mass() > 1e-9):
        raise ValueError(f"{what}: profile has no area")
    return face


# ----------------------------------------------------------------------------------------------
# features
# ----------------------------------------------------------------------------------------------
def _revolution_faces_to_bspline(shape: TopoDS_Shape) -> TopoDS_Shape:
    """Replace generic surfaces of revolution by B-spline surfaces (planes, cylinders, cones, spheres and
    tori are kept analytic).

    An arc whose centre is off the axis but which ends on it (a dome) revolves into a
    SURFACE_OF_REVOLUTION with a pole; that face does not survive a STEP round trip (it comes back
    with zero area and the solid invalid), so SolidWorks would get a broken part."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.GeomAbs import GeomAbs_SurfaceOfRevolution
    from OCP.ShapeCustom import ShapeCustom

    exp = TopExp_Explorer(shape, TopAbs_FACE)
    found = False
    while exp.More():
        if BRepAdaptor_Surface(TopoDS.Face_s(exp.Current())).GetType() == GeomAbs_SurfaceOfRevolution:
            found = True
            break
        exp.Next()
    if not found:
        return shape
    try:
        res = ShapeCustom.ConvertToBSpline_s(shape, False, True, False, False)
        sols = solids_of(res)
        if sols:
            res = _pack_solids(sols)
            v0, v1 = volume_mm3(shape), volume_mm3(res)
            if is_valid(res) and abs(v1 - v0) <= 1e-4 * max(1.0, abs(v0)):
                return res
    except _GEOM_ERRORS:  # pragma: no cover - defensive
        pass
    return shape


def _snap_profile_to_axis(profile: Dict[str, Any], a1, a2, what: str) -> Dict[str, Any]:
    """Copy of a revolve profile with every vertex closer than AXIS_SNAP to the axis put exactly on it.

    Spec coordinates are rounded (1e-4 mm), so the profile edge that is meant to lie on the axis usually
    ends a hair to one side of it; OCC then either refuses the revolve or makes a needle-thin core.
    Also checks that the profile stays on one side of the axis."""
    ax, ay = a1
    dx, dy = a2[0] - ax, a2[1] - ay
    ln = math.hypot(dx, dy)
    dx, dy = dx / ln, dy / ln
    sides: List[float] = []

    def snap(p):
        p = _finite_pt(p, what)
        t = (p[0] - ax) * dx + (p[1] - ay) * dy
        dist = (p[0] - ax) * dy - (p[1] - ay) * dx          # signed distance from the axis
        if abs(dist) <= AXIS_SNAP:
            return [ax + t * dx, ay + t * dy]
        sides.append(dist)
        return [p[0], p[1]]

    def snap_loop(loop):
        if "circle" in loop:
            c = _finite_pt(loop["circle"]["c"], what)
            r = float(loop["circle"]["r"])
            dist = (c[0] - ax) * dy - (c[1] - ay) * dx
            if abs(dist) < r - AXIS_SNAP:
                raise ValueError(f"{what}: circle crosses the revolve axis")
            sides.append(dist)
            return loop
        out = {"start": snap(loop["start"]), "segs": []}
        for seg in loop.get("segs", []):
            typ = seg.get("type", "line")
            new = dict(seg)
            if typ == "spline":
                new["pts"] = [snap(p) for p in seg["pts"]]
            elif "to" in seg:
                new["to"] = snap(seg["to"])
            if typ == "arc":
                c = _finite_pt(seg["via"], what)
                sides.append((c[0] - ax) * dy - (c[1] - ay) * dx)
            out["segs"].append(new)
        return out

    profile = _as_profile(profile)
    res = {"outer": snap_loop(profile["outer"]), "holes": [snap_loop(h) for h in (profile.get("holes") or [])]}
    if sides and min(sides) < -AXIS_SNAP and max(sides) > AXIS_SNAP:
        raise ValueError(f"{what}: revolve profile crosses the axis ({min(sides):.4f} .. {max(sides):.4f} mm from it)")
    return res


def _feature_tool(feat: Dict[str, Any]) -> TopoDS_Shape:
    """Solid of one (un-patterned) feature in part-local coordinates."""
    ftype = feat.get("type", "extrude")
    fname = feat.get("name", "?")
    if ftype == "extrude":
        depth = float(feat["depth"])
        if not (depth > 0) or not math.isfinite(depth):
            raise ValueError(f"extrude depth must be > 0 (got {depth})")
        plane = _Plane(feat["plane"], float(feat.get("offset", 0.0)))
        face = _profile_face(plane, feat["profile"], f"profile of '{fname}'")
        n = plane.normal
        tool = BRepPrimAPI_MakePrism(face, gp_Vec(n[0] * depth, n[1] * depth, n[2] * depth)).Shape()
    elif ftype == "revolve":
        if abs(float(feat.get("offset", 0.0) or 0.0)) > PT_TOL:
            raise ValueError("revolve profiles lie on the plane with offset 0 (SPEC 3.1)")
        plane = _Plane(feat["plane"], 0.0)
        a1, a2 = (_finite_pt(p, "revolve axis") for p in feat["axis"])
        if _dist2(a1, a2) <= PT_TOL:
            raise ValueError("revolve axis points coincide")
        profile = _snap_profile_to_axis(feat["profile"], a1, a2, f"profile of '{fname}'")
        face = _profile_face(plane, profile, f"profile of '{fname}'")
        p1, p2 = plane.xyz(a1), plane.xyz(a2)
        d = (p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2])
        try:
            mk = BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(*p1), gp_Dir(*d)))
            mk.Build()
            if not mk.IsDone():
                raise ValueError("revolve failed")
            tool = mk.Shape()
        except _GEOM_ERRORS as exc:
            raise ValueError(f"revolve failed ({exc}); does the profile cross or miss the axis?") from exc
        tool = _revolution_faces_to_bspline(tool)
    else:
        raise ValueError(f"unknown feature type '{ftype}'")
    sols = solids_of(tool)
    if not sols:
        raise ValueError("feature did not produce a solid")
    tool = _orient_solid(_pack_solids(sols))
    if not is_valid(tool):
        raise ValueError("feature solid is invalid (profile crossing the revolve axis / self-intersecting?)")
    return tool


def _pattern_copies(tool: TopoDS_Shape, pattern: Optional[Dict[str, Any]]) -> List[TopoDS_Shape]:
    if not pattern:
        return [tool]
    count = int(pattern.get("count", 1))
    if count < 1:
        raise ValueError(f"pattern count must be >= 1 (got {count})")
    d = [float(c) for c in pattern["dir"]]
    if len(d) != 3 or not all(math.isfinite(c) for c in d):
        raise ValueError(f"bad pattern dir {pattern['dir']!r}")
    out = [tool]
    for k in range(1, count):
        tr = gp_Trsf()
        tr.SetTranslation(gp_Vec(d[0] * k, d[1] * k, d[2] * k))
        out.append(tool.Moved(TopLoc_Location(tr)))
    return out


def build_part_with_report(spec: Dict[str, Any]) -> Tuple[cq.Shape, List[Dict[str, Any]]]:
    """Build a part and return (shape, report).

    report: one dict per feature {feature, op, type, copies, tool_volume, volume_before, volume_after,
    pieces, seconds, warning, fuzzy, strategy, check_error} plus a final {"feature": "<clean>", ...} entry.
    ``warning`` is None or a string (a cut that removed nothing, a part in several pieces, ...): things
    the user should see but that do not stop the build. Every feature is either applied and verified by
    a volume identity (see _verified_boolean) or raises CadBuildError - nothing is skipped silently."""
    name = str(spec.get("name", "?"))
    if spec.get("kind") == "hub":
        return _build_hub(spec)
    feats = spec.get("features") or []
    if not feats:
        raise CadBuildError(name, None, "part has no features")
    # Fast pass: BRepCheck (the most expensive single call) only on the finished part. If that fails,
    # the careful pass checks after every feature so the error names the feature that broke the solid.
    try:
        body, report = _apply_features(name, feats, careful=False)
        if not is_valid(body):
            raise CadBuildError(name, None, "invalid solid")
    except CadBuildError:
        body, report = _apply_features(name, feats, careful=True)
        if not is_valid(body):  # pragma: no cover - the careful pass validates every step
            raise CadBuildError(name, None, "the finished part is not a valid solid")
    vol = report[-1]["volume_after"]
    t0 = time.perf_counter()
    cleaned = _clean(body)
    sols = solids_of(cleaned)
    warning = None
    if len(sols) > 1:
        pieces = ", ".join(
            f"{volume_mm3(x):.1f} mm3 at {[round(c, 1) for c in centre_of_mass(x)]}" for x in sols[:6]
        )
        warning = f"part is {len(sols)} separate solids ({pieces})"
    report.append(
        {
            "feature": "<clean>",
            "op": "clean",
            "type": "unify",
            "copies": 0,
            "tool_volume": 0.0,
            "volume_before": vol,
            "volume_after": volume_mm3(cleaned),
            "pieces": len(sols),
            "seconds": time.perf_counter() - t0,
            "warning": warning,
            "fuzzy": None,
            "strategy": None,
            "check_error": None,
        }
    )
    return _to_cq(cleaned), report


def _apply_features(name: str, feats: Sequence[Dict[str, Any]], careful: bool) -> Tuple[TopoDS_Shape, List[Dict[str, Any]]]:
    report: List[Dict[str, Any]] = []
    body: Optional[TopoDS_Shape] = None
    vol = 0.0
    for idx, feat in enumerate(feats):
        fname = str(feat.get("name", f"feature{idx}"))
        op = feat.get("op", "add")
        t0 = time.perf_counter()
        warning = None
        if op not in ("add", "cut"):
            raise CadBuildError(name, fname, f"unknown op '{op}'")
        try:
            tool = _feature_tool(feat)
            tools = _pattern_copies(tool, feat.get("pattern"))
        except CadBuildError:
            raise
        except _GEOM_ERRORS as exc:
            raise CadBuildError(name, fname, str(exc)) from exc
        tool_vol = volume_mm3(tool)
        if not (tool_vol > VOL_EPS):
            raise CadBuildError(name, fname, "feature solid is empty (zero volume)")
        info: Dict[str, Any] = {}
        try:
            if body is None:
                if op == "cut":
                    raise CadBuildError(name, fname, "first feature is a cut: nothing to cut from")
                if len(tools) == 1:
                    new, new_vol = tools[0], tool_vol
                else:
                    new, new_vol, info = _verified_boolean("add", tools[0], tools[1:], tool_vol, None, careful)
            else:
                new, new_vol, info = _verified_boolean(op, body, tools, vol, None, careful)
        except CadBuildError:
            raise
        except _GEOM_ERRORS as exc:
            raise CadBuildError(name, fname, f"{op} failed: {exc}") from exc
        sols = solids_of(new)
        if not sols or not (new_vol > VOL_EPS):
            raise CadBuildError(name, fname, f"{op} left an empty part")
        scale = max(1.0, abs(vol))
        if body is not None:
            if op == "cut" and new_vol > vol - VOL_EPS * scale:
                warning = "cut removed no material"
            elif op == "add" and new_vol < vol + VOL_EPS * scale:
                warning = "add contributed no material"
        report.append(
            {
                "feature": fname,
                "op": op,
                "type": feat.get("type", "extrude"),
                "copies": len(tools),
                "tool_volume": tool_vol,
                "volume_before": vol,
                "volume_after": new_vol,
                "pieces": len(sols),            # may be > 1 mid-way (a later feature joins the pieces)
                "seconds": time.perf_counter() - t0,
                "warning": warning,
                "fuzzy": info.get("fuzzy"),
                "strategy": info.get("strategy"),
                "check_error": info.get("error"),
            }
        )
        body, vol = new, new_vol
    assert body is not None
    return body, report


def report_warnings(report: Sequence[Dict[str, Any]]) -> List[str]:
    """'feature: warning' strings of a build report."""
    return [f"{r['feature']}: {r['warning']}" for r in report if r.get("warning")]


def build_part(spec: Dict[str, Any]) -> cq.Shape:
    """PartSpec -> single valid Solid (or Compound of solids if the features are disjoint), part-local coords.

    Raises CadBuildError naming the part and feature when a feature is invalid or leaves nothing."""
    return build_part_with_report(spec)[0]


# ----------------------------------------------------------------------------------------------
# hub (SPEC 3.3)
# ----------------------------------------------------------------------------------------------
class HeightSurface:
    """Tensor-product cubic B-spline height field z(x, y) with x == u and y == v exactly."""

    def __init__(self, tx: np.ndarray, ty: np.ndarray, coef: np.ndarray, max_dev: float, knot_spacing: float):
        self.tx = np.asarray(tx, float)          # full (clamped) knot vectors
        self.ty = np.asarray(ty, float)
        self.coef = np.asarray(coef, float)      # (len(tx) - 4, len(ty) - 4)
        self.max_dev = float(max_dev)            # max |z_fit - z_grid| over the given grid points
        self.knot_spacing = float(knot_spacing)
        self.max_dev_all = float(max_dev)        # ... over the whole grid (max_dev: inside the mask only)
        self.rms_dev = float("nan")
        self._occ = None

    def shifted(self, dz: float) -> "HeightSurface":
        """The same surface moved by dz along z."""
        out = HeightSurface(self.tx, self.ty, self.coef + float(dz), self.max_dev, self.knot_spacing)
        out.max_dev_all, out.rms_dev = self.max_dev_all, self.rms_dev
        return out

    @property
    def x_range(self) -> Tuple[float, float]:
        return float(self.tx[0]), float(self.tx[-1])

    @property
    def y_range(self) -> Tuple[float, float]:
        return float(self.ty[0]), float(self.ty[-1])

    def z(self, x, y) -> np.ndarray:
        """Evaluate at scattered points (broadcast x against y). Points outside the domain are clamped."""
        from scipy.interpolate import BSpline

        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        shp = x.shape
        xf = np.clip(x.ravel(), self.tx[0], self.tx[-1])
        yf = np.clip(y.ravel(), self.ty[0], self.ty[-1])
        bx = BSpline.design_matrix(xf, self.tx, 3)
        by = BSpline.design_matrix(yf, self.ty, 3)
        val = np.asarray((bx @ self.coef) * by.toarray()).sum(axis=1)
        return val.reshape(shp)

    def to_occ(self) -> Geom_BSplineSurface:
        if self._occ is not None:
            return self._occ

        def greville(t):
            return (t[1:-3] + t[2:-2] + t[3:-1]) / 3.0

        def knots_mults(t):
            ks, ms = np.unique(t, return_counts=True)
            ka = TColStd_Array1OfReal(1, len(ks))
            ma = TColStd_Array1OfInteger(1, len(ks))
            for i, (k, m) in enumerate(zip(ks, ms)):
                ka.SetValue(i + 1, float(k))
                ma.SetValue(i + 1, int(m))
            return ka, ma

        gx, gy = greville(self.tx), greville(self.ty)
        na, nb = self.coef.shape
        poles = TColgp_Array2OfPnt(1, na, 1, nb)
        for i in range(na):
            xi = float(gx[i])
            for j in range(nb):
                poles.SetValue(i + 1, j + 1, gp_Pnt(xi, float(gy[j]), float(self.coef[i, j])))
        uk, um = knots_mults(self.tx)
        vk, vm = knots_mults(self.ty)
        self._occ = Geom_BSplineSurface(poles, uk, vk, um, vm, 3, 3, False, False)
        return self._occ


def _uniform_grid(vals, what: str) -> np.ndarray:
    v = np.asarray(vals, float).ravel()
    if v.size < 4:
        raise ValueError(f"hub {what} needs at least 4 samples")
    d = np.diff(v)
    if not np.all(np.isfinite(v)) or not np.all(d > 0):
        raise ValueError(f"hub {what} must be finite and strictly increasing")
    if np.max(np.abs(d - d.mean())) > 1e-6 * max(1.0, abs(d.mean())) + 1e-9:
        raise ValueError(f"hub {what} must be uniformly spaced")
    return v


def _pad_axis(v: np.ndarray, z: np.ndarray, axis: int, n_lo: int, n_hi: int) -> Tuple[np.ndarray, np.ndarray]:
    """Extend a uniform grid by n cells on each side, extrapolating z along ``axis`` with a
    least-squares quadratic through the last 6 samples (keeps slope and curvature, tolerates noise)."""
    if n_lo <= 0 and n_hi <= 0:
        return v, z
    h = float(np.mean(np.diff(v)))
    z = np.moveaxis(z, axis, 0)
    m = min(6, z.shape[0])
    deg = min(2, m - 1)
    k = np.arange(m, dtype=float)
    rest = z.shape[1:]
    polyfit, polyval = np.polynomial.polynomial.polyfit, np.polynomial.polynomial.polyval
    parts_v, parts_z = [], []
    if n_lo > 0:
        c = polyfit(k, z[:m].reshape(m, -1), deg)
        kk = np.arange(-n_lo, 0, dtype=float)
        parts_v.append(v[0] + kk * h)
        parts_z.append(polyval(kk, c).T.reshape((n_lo,) + rest))
    parts_v.append(v)
    parts_z.append(z)
    if n_hi > 0:
        c = polyfit(k, z[-m:].reshape(m, -1), deg)
        kk = np.arange(m, m + n_hi, dtype=float)
        parts_v.append(v[-1] + (kk - m + 1) * h)
        parts_z.append(polyval(kk, c).T.reshape((n_hi,) + rest))
    return np.concatenate(parts_v), np.moveaxis(np.concatenate(parts_z, axis=0), 0, axis)


def _clamped_knots(v: np.ndarray, spacing: float) -> np.ndarray:
    """Clamped cubic knot vector over [v0, v1] with about ``spacing`` between interior knots;
    falls back to not-a-knot interpolation knots when the spacing reaches the sample spacing."""
    lo, hi = float(v[0]), float(v[-1])
    h = float(np.mean(np.diff(v)))
    if spacing <= h * 1.05:
        interior = v[2:-2]
    else:
        n_span = max(1, int(round((hi - lo) / spacing)))
        n_span = min(n_span, len(v) - 3)
        interior = np.linspace(lo, hi, n_span + 1)[1:-1]
    return np.concatenate(([lo] * 4, interior, [hi] * 4))


def fit_height_surface(
    grid_x,
    grid_y,
    top_z,
    tol: float = HUB_FIT_TOL,
    tol_max: float = HUB_FIT_TOL_MAX,
    cover: Optional[Tuple[float, float, float, float]] = None,
    mask: Optional[np.ndarray] = None,
) -> HeightSurface:
    """Least-squares tensor-product cubic B-spline through a uniform height grid.

    Knot spacings 16, 12, 8, 6, 5, 4, 3, ... mm (finally interpolation at the grid spacing) are tried
    from coarse to fine and the first fit within ``tol`` of every grid point wins: the lightest surface
    that is accurate enough (boolean time grows quickly with the number of poles, and a coarse fit
    smooths measurement noise instead of interpolating it). If no least-squares fit reaches ``tol`` the
    interpolating surface (deviation 0) is used.

    Deviation = vertical distance at the grid points selected by ``mask`` (bool, same shape as top_z;
    default all points) - an upper bound of the normal distance. ``max_dev_all`` on the result is the
    deviation over the whole grid.

    The grid is first padded (>= 2 cells, >= 4 mm, and enough to contain ``cover`` =
    (xmin, ymin, xmax, ymax) plus a margin) by quadratic extrapolation so the surface always
    over-hangs the hub outline; padded samples get a low weight so they do not disturb the fit."""
    from scipy.interpolate import BSpline

    gx = _uniform_grid(grid_x, "grid_x")
    gy = _uniform_grid(grid_y, "grid_y")
    z = np.asarray(top_z, float)
    if z.shape != (gy.size, gx.size):
        raise ValueError(f"hub height grid must have shape (len(grid_y), len(grid_x)) = {(gy.size, gx.size)}, got {z.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("hub height grid contains NaN / inf")
    if mask is not None:
        mask = np.asarray(mask, bool)
        if mask.shape != z.shape or not mask.any():
            mask = None
    hx, hy = float(np.mean(np.diff(gx))), float(np.mean(np.diff(gy)))

    def n_pad(lo_need, hi_need, h):
        base = max(2, int(math.ceil(4.0 / h)))
        return (max(base, int(math.ceil(lo_need / h)) + 2), max(base, int(math.ceil(hi_need / h)) + 2))

    if cover is None:
        cover = (gx[0], gy[0], gx[-1], gy[-1])
    px = n_pad(gx[0] - cover[0], cover[2] - gx[-1], hx)
    py = n_pad(gy[0] - cover[1], cover[3] - gy[-1], hy)
    px_g, zp = _pad_axis(gx, z, 1, *px)
    py_g, zp = _pad_axis(gy, zp, 0, *py)
    ix = slice(px[0], px[0] + gx.size)
    iy = slice(py[0], py[0] + gy.size)
    wx = np.full(px_g.size, math.sqrt(_PAD_WEIGHT))
    wy = np.full(py_g.size, math.sqrt(_PAD_WEIGHT))
    wx[ix] = 1.0
    wy[iy] = 1.0
    zw = zp * wy[:, None] * wx[None, :]

    h_min = min(hx, hy)
    spacings = [sp for sp in (16.0, 12.0, 8.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.5, 1.0) if sp > 1.05 * h_min] + [h_min]
    best: Optional[HeightSurface] = None
    for sp in spacings:
        tx = _clamped_knots(px_g, max(sp, hx))
        ty = _clamped_knots(py_g, max(sp, hy))
        ax = BSpline.design_matrix(px_g, tx, 3).toarray()      # (nx, na)
        ay = BSpline.design_matrix(py_g, ty, 3).toarray()      # (ny, nb)
        # separable weighted least squares:  zp (ny, nx) ~= ay @ coef.T @ ax.T
        tmp = np.linalg.lstsq(ay * wy[:, None], zw, rcond=None)[0]           # (nb, nx)
        coef = np.linalg.lstsq(ax * wx[:, None], tmp.T, rcond=None)[0]       # (na, nb)
        err = np.abs((ay @ coef.T @ ax.T)[iy, ix] - z)
        dev = float(err[mask].max()) if mask is not None else float(err.max())
        cand = HeightSurface(tx, ty, coef, dev, sp)
        cand.max_dev_all = float(err.max())
        cand.rms_dev = float(np.sqrt(np.mean((err[mask] if mask is not None else err) ** 2)))
        if dev <= tol:
            return cand
        if best is None or dev < best.max_dev:
            best = cand
    assert best is not None
    return best


def _hub_block(spec: Dict[str, Any]) -> Dict[str, Any]:
    hub = spec.get("hub")
    if not isinstance(hub, dict):
        raise CadBuildError(str(spec.get("name", "?")), None, "kind == 'hub' but the spec has no 'hub' block")
    return hub


def _profile_bounds(profile: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """(amin, bmin, amax, bmax) of a profile's outer loop from the true curve geometry."""
    wire = _loop_wire(_Plane("XY", 0.0), _as_profile(profile)["outer"], "outline")
    (x0, y0, _), (x1, y1, _) = bbox(wire)
    return x0, y0, x1, y1


def _loop_polyline(loop: Dict[str, Any], n_curve: int = 24) -> np.ndarray:
    """(n, 2) closed polyline approximating a Loop (curved segments sampled at n_curve points)."""
    from OCP.BRepAdaptor import BRepAdaptor_Curve
    from OCP.BRepTools import BRepTools_WireExplorer
    from OCP.GeomAbs import GeomAbs_Line

    wire = _loop_wire(_Plane("XY", 0.0), loop, "loop")
    pts: List[Tuple[float, float]] = []
    exp = BRepTools_WireExplorer(wire)
    while exp.More():
        edge = exp.Current()
        cur = BRepAdaptor_Curve(edge)
        n = 2 if cur.GetType() == GeomAbs_Line else n_curve
        us = np.linspace(cur.FirstParameter(), cur.LastParameter(), n)
        if edge.Orientation() == TopAbs_REVERSED:
            us = us[::-1]
        for u in us[:-1]:
            q = cur.Value(float(u))
            pts.append((q.X(), q.Y()))
        exp.Next()
    return np.asarray(pts, float)


def _profile_polygon(profile: Dict[str, Any]):
    """shapely Polygon of a Profile (outer minus holes), curves sampled."""
    from shapely.geometry import Polygon

    profile = _as_profile(profile)
    poly = Polygon(_loop_polyline(profile["outer"]), [_loop_polyline(h) for h in (profile.get("holes") or [])])
    return poly if poly.is_valid else poly.buffer(0)


def _hub_region(hub: Dict[str, Any]):
    """shapely region covered by the hub in plan view (outline minus windows)."""
    region = _profile_polygon(hub["outline"])
    for win in hub.get("windows", []) or []:
        region = region.difference(_profile_polygon(win))
    return region


def hub_surfaces(spec: Dict[str, Any], tol: float = HUB_FIT_TOL) -> Tuple[HeightSurface, HeightSurface, Dict[str, Any]]:
    """(top, under, info): the fitted top and underside surfaces of a hub spec, exactly as build_hub uses them.

    info = {top_dev, under_dev (max |fit - grid| at the grid points inside the outline, mm), top_rms,
    under_rms, top_dev_all, under_dev_all, top_knot_spacing, under_knot_spacing, top_poles, under_poles,
    under_from ("under_z" | "thickness"), grid_points_inside, min_gap, max_gap (top - under at those points)}."""
    import shapely

    hub = _hub_block(spec)
    cover = _profile_bounds(hub["outline"])
    gx = _uniform_grid(hub["grid_x"], "grid_x")
    gy = _uniform_grid(hub["grid_y"], "grid_y")
    hx, hy = float(np.mean(np.diff(gx))), float(np.mean(np.diff(gy)))
    region = _hub_region(hub)
    xx, yy = np.meshgrid(gx, gy)
    # one grid cell of margin: the surface must also be right just outside the edge samples
    mask = shapely.contains_xy(region.buffer(max(hx, hy)), xx, yy)
    if not mask.any():
        raise ValueError("no height-grid point lies inside the hub outline")
    top = fit_height_surface(gx, gy, hub["top_z"], tol=tol, cover=cover, mask=mask)
    if hub.get("under_z") is not None:
        under = fit_height_surface(gx, gy, hub["under_z"], tol=tol, cover=cover, mask=mask)
        under_from = "under_z"
    else:
        thickness = float(hub["thickness"])
        if not (thickness > 0):
            raise ValueError(f"thickness must be > 0 (got {thickness})")
        under = top.shifted(-thickness)
        under_from = "thickness"
    gap = top.z(xx[mask], yy[mask]) - under.z(xx[mask], yy[mask])
    info = {
        "top_dev": top.max_dev, "under_dev": under.max_dev,
        "top_rms": top.rms_dev, "under_rms": under.rms_dev,
        "top_dev_all": top.max_dev_all, "under_dev_all": under.max_dev_all,
        "top_knot_spacing": top.knot_spacing, "under_knot_spacing": under.knot_spacing,
        "top_poles": list(top.coef.shape), "under_poles": list(under.coef.shape),
        "under_from": under_from, "grid_points_inside": int(mask.sum()),
        "min_gap": float(gap.min()), "max_gap": float(gap.max()),
    }
    return top, under, info


def hub_top_surface(spec: Dict[str, Any], tol: float = HUB_FIT_TOL) -> HeightSurface:
    """The fitted top surface of a hub spec (same fit as build_hub uses)."""
    return hub_surfaces(spec, tol)[0]


def hub_under_surface(spec: Dict[str, Any], tol: float = HUB_FIT_TOL) -> HeightSurface:
    """The fitted underside surface of a hub spec (from "under_z", else the top shifted by -thickness)."""
    return hub_surfaces(spec, tol)[1]


def _unit(v, what: str) -> np.ndarray:
    a = np.asarray(v, float).ravel()
    n = float(np.linalg.norm(a))
    if a.size != 3 or not np.isfinite(n) or n < 1e-9:
        raise ValueError(f"{what}: bad direction {v!r}")
    return a / n


def _slab_exit(top: HeightSurface, under: HeightSurface, pts: np.ndarray, direction: np.ndarray, s_max: float) -> float:
    """Largest s in [0, s_max] at which any of pts + s*direction is still inside the hub slab
    (between the top and the underside surface). 0 if never inside."""
    s = np.linspace(0.0, s_max, int(max(40, math.ceil(s_max / 0.25))) + 1)
    p = pts[None, :, :] + s[:, None, None] * direction[None, None, :]
    inside = (p[..., 2] <= top.z(p[..., 0], p[..., 1]) + 1e-9) & (p[..., 2] >= under.z(p[..., 0], p[..., 1]) - 1e-9)
    hit = np.nonzero(inside.any(axis=1))[0]
    return float(s[hit[-1]]) if hit.size else 0.0


def _seat_tools(seat: Dict[str, Any], top: HeightSurface, under: HeightSurface, reach: float):
    """(pocket solid or None, hole solid or None, info) for one seat. ``reach``: how far along +-n to look
    for hub material (a few hub thicknesses)."""
    sname = str(seat.get("name", "seat"))
    o = np.asarray(seat["origin"], float).ravel()
    if o.size != 3 or not np.all(np.isfinite(o)):
        raise ValueError(f"seat '{sname}': bad origin {seat['origin']!r}")
    n = _unit(seat["n"], f"seat '{sname}' n")
    u = _unit(seat["u"], f"seat '{sname}' u")
    w = _unit(seat["w"], f"seat '{sname}' w")
    if max(abs(u @ n), abs(w @ n), abs(u @ w)) > 1e-3:
        raise ValueError(f"seat '{sname}': u, n, w are not mutually perpendicular")
    # exact in-plane frame: keep n, re-square u and w against it
    u = _unit(u - (u @ n) * n, "u")
    w = _unit(w - (w @ n) * n - (w @ u) * u, "w")
    length, width = float(seat["length"]), float(seat["width"])
    if not (length > 0 and width > 0):
        raise ValueError(f"seat '{sname}': length and width must be > 0")
    hole_d = float(seat.get("hole_d", 0.0) or 0.0)
    s_max = reach + max(length, width)

    # --- pocket: rectangle on the seat plane, swept along +n until clear of the hub slab
    a = np.linspace(-0.5, 0.5, 9)
    rect = np.array([o + ua * length * u + wa * width * w for ua in a for wa in a])
    depth = _slab_exit(top, under, rect, n, s_max)
    pocket = None
    if depth > 0:
        h = depth + 1.0
        corners = [o + su * length / 2 * u + sw * width / 2 * w for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        mw = BRepBuilderAPI_MakeWire()
        for i in range(4):
            mw.Add(BRepBuilderAPI_MakeEdge(gp_Pnt(*corners[i]), gp_Pnt(*corners[(i + 1) % 4])).Edge())
        face = BRepBuilderAPI_MakeFace(mw.Wire(), True).Face()
        pocket = _orient_solid(BRepPrimAPI_MakePrism(face, gp_Vec(*(n * h))).Shape())
    # how much hub is left under the landing (toward the shell) at its centre and corners
    zc = np.array([o] + [o + su * length / 2 * u + sw * width / 2 * w for su, sw in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    floor = top.z(zc[:, 0], zc[:, 1]) - zc[:, 2]              # > 0: material between the landing and the top face

    # --- hole: cylinder along -n right through the hub slab. Its axis passes through seat["hole"]
    #     when given, otherwise through the origin.
    hole = None
    hole_len = 0.0
    hc = o
    hole_from = "origin"
    if hole_d > 0:
        if seat.get("hole") is not None:
            hp = np.asarray(seat["hole"], float).ravel()
            if hp.size != 3 or not np.all(np.isfinite(hp)):
                raise ValueError(f"seat '{sname}': bad hole point {seat['hole']!r}")
            hc = hp - ((hp - o) @ n) * n          # the same axis, referred to the seat plane
            hole_from = "hole"
        r = hole_d / 2.0
        ang = np.linspace(0, 2 * math.pi, 16, endpoint=False)
        ring = np.array([hc] + [hc + r * (math.cos(t) * u + math.sin(t) * w) for t in ang])
        up = _slab_exit(top, under, ring, -n, s_max)       # toward the shell
        down = _slab_exit(top, under, ring, n, s_max)      # toward the head (pocket side)
        hole_len = up + down + 2.0
        start = hc + n * (down + 1.0)
        circ = gp_Circ(gp_Ax2(gp_Pnt(*start), gp_Dir(*(-n))), r)
        cw = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(circ).Edge()).Wire()
        cface = BRepBuilderAPI_MakeFace(cw, True).Face()
        hole = _orient_solid(BRepPrimAPI_MakePrism(cface, gp_Vec(*(-n * hole_len))).Shape())
    info = {
        "name": sname,
        "pocket_depth": depth,
        "floor_min": float(floor.min()),
        "floor_centre": float(floor[0]),
        "hole_length": hole_len,
        "hole_centre": [float(c) for c in hc],
        "hole_from": hole_from,
        "hole_offset": float(np.linalg.norm(hc - o)),
    }
    return pocket, hole, info


def _build_hub(spec: Dict[str, Any]) -> Tuple[cq.Shape, List[Dict[str, Any]]]:
    name = str(spec.get("name", "hub"))
    hub = _hub_block(spec)
    report: List[Dict[str, Any]] = []

    def entry(feature, op, t0, v0, v1, warning=None, **extra):
        d = {
            "feature": feature,
            "op": op,
            "type": "hub",
            "copies": 1,
            "tool_volume": 0.0,
            "volume_before": v0,
            "volume_after": v1,
            "pieces": 1,
            "seconds": time.perf_counter() - t0,
            "warning": warning,
            "fuzzy": None,
            "strategy": None,
            "check_error": None,
        }
        d.update(extra)
        report.append(d)

    # ---- the two surfaces
    t0 = time.perf_counter()
    try:
        top, under, fit = hub_surfaces(spec)
        cover = _profile_bounds(hub["outline"])
    except _GEOM_ERRORS as exc:
        raise CadBuildError(name, "surfaces", str(exc)) from exc
    if fit["min_gap"] <= 0.05:
        raise CadBuildError(
            name, "surfaces",
            f"the underside is not below the top surface everywhere inside the outline (smallest gap {fit['min_gap']:.3f} mm)",
        )
    gx = np.asarray(hub["grid_x"], float)
    gy = np.asarray(hub["grid_y"], float)
    over = max(gx[0] - cover[0], cover[2] - gx[-1], gy[0] - cover[1], cover[3] - gy[-1])
    warns = []
    if over > 1e-6:
        warns.append(f"outline extends {over:.2f} mm beyond the height grid; the surfaces are extrapolated there")
    for key in ("top", "under"):
        if fit[key + "_dev"] > HUB_FIT_TOL_MAX * 1.001:
            warns.append(f"{key} surface fit deviation {fit[key + '_dev']:.3f} mm exceeds {HUB_FIT_TOL_MAX} mm")
    entry("surfaces", "fit", t0, 0.0, 0.0, "; ".join(warns) or None, **fit)

    # ---- outline prism trimmed between the two surfaces
    t0 = time.perf_counter()
    try:
        zmin = min(float(top.coef.min()), float(under.coef.min())) - 5.0
        zmax = max(float(top.coef.max()), float(under.coef.max())) + 5.0
        height = zmax - zmin

        def below(surf: HeightSurface) -> TopoDS_Shape:
            """Everything under a surface: its face over the outline bounding box (+ margin) swept down."""
            (u0, u1), (v0, v1) = surf.x_range, surf.y_range
            u0, u1 = max(u0, cover[0] - 2.0), min(u1, cover[2] + 2.0)
            v0, v1 = max(v0, cover[1] - 2.0), min(v1, cover[3] + 2.0)
            face = BRepBuilderAPI_MakeFace(surf.to_occ(), u0, u1, v0, v1, 1e-7).Face()
            solid = _orient_solid(BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, -(height + 10.0))).Shape())
            if not is_valid(solid):
                raise ValueError("surface solid is not valid")
            return solid

        below_top, below_under = below(top), below(under)
        plane = _Plane("XY", zmin)
        vec = gp_Vec(0, 0, height)
        prism = _orient_solid(
            BRepPrimAPI_MakePrism(_profile_face(plane, hub["outline"], "hub outline"), vec).Shape()
        )
        wins = []
        for i, win in enumerate(hub.get("windows", []) or []):
            wins.append(_orient_solid(BRepPrimAPI_MakePrism(_profile_face(plane, win, f"hub window {i}"), vec).Shape()))
    except _GEOM_ERRORS as exc:
        raise CadBuildError(name, "outline", str(exc)) from exc
    try:
        body = _robust_boolean("common", prism, [below_top])
        if not solids_of(body):
            raise ValueError("outline prism does not reach the top surface")
        body = _robust_boolean("cut", body, [below_under])
        if not solids_of(body):
            raise ValueError("nothing left between the top and the underside surface")
    except _GEOM_ERRORS as exc:
        raise CadBuildError(name, "outline", f"trimming the outline prism between the surfaces failed: {exc}") from exc
    vol = volume_mm3(body)
    # independent estimate: integral of (top - under) over the outline on a fine raster
    import shapely

    step = 0.25
    xs = np.arange(cover[0], cover[2], step) + step / 2
    ys = np.arange(cover[1], cover[3], step) + step / 2
    xx, yy = np.meshgrid(xs, ys)
    inside = shapely.contains_xy(_profile_polygon(hub["outline"]), xx, yy)
    est = float(np.clip(top.z(xx[inside], yy[inside]) - under.z(xx[inside], yy[inside]), 0.0, None).sum() * step * step)
    warn = None
    if abs(vol - est) > 0.01 * est + 1.0:
        warn = f"hub volume {vol:.0f} mm3 differs from the numerical estimate {est:.0f} mm3"
    entry("outline", "common", t0, 0.0, vol, warn, estimate=est)

    if wins:
        t0 = time.perf_counter()
        try:
            new, nv, info = _verified_boolean("cut", body, wins, vol)
            if not solids_of(new):
                raise ValueError("windows removed the whole hub")
        except _GEOM_ERRORS as exc:
            raise CadBuildError(name, "windows", str(exc)) from exc
        entry("windows", "cut", t0, vol, nv, "windows removed no material" if nv > vol - VOL_EPS else None,
              fuzzy=info.get("fuzzy"), strategy=info.get("strategy"), check_error=info.get("error"), copies=len(wins))
        body, vol = new, nv

    # ---- seats: all pockets and holes in one boolean, seat by seat if that fails
    seats = hub.get("seats", []) or []
    if seats:
        t0 = time.perf_counter()
        tools, per_seat, infos = [], [], []
        reach = 3.0 * max(fit["max_gap"], float(hub.get("thickness", 0.0) or 0.0))
        for seat in seats:
            try:
                pocket, hole, info = _seat_tools(seat, top, under, reach)
            except _GEOM_ERRORS as exc:
                raise CadBuildError(name, f"seat {seat.get('name', '?')}", str(exc)) from exc
            st = [t for t in (pocket, hole) if t is not None]
            tools += st
            per_seat.append((info["name"], st))
            infos.append(info)
        if tools:
            info = {}
            try:
                new, nv, info = _verified_boolean("cut", body, tools, vol, tol=max(0.05, 2e-5 * vol))
            except _GEOM_ERRORS:
                new, nv = body, vol
                for sname, st in per_seat:
                    if not st:
                        continue
                    try:
                        new, nv, info = _verified_boolean("cut", new, st, nv, tol=max(0.05, 2e-5 * vol))
                    except _GEOM_ERRORS as exc:
                        raise CadBuildError(name, f"seat {sname}", f"cut failed: {exc}") from exc
                info = dict(info, strategy="seat-by-seat")
            if not solids_of(new):
                raise CadBuildError(name, "seats", "seat cuts removed the whole hub")
            warns = []
            shallow = [i["name"] for i in infos if i["pocket_depth"] <= 0]
            if shallow:
                warns.append("seat plane lies outside the hub (no pocket cut): " + ", ".join(shallow))
            thin = [f"{i['name']} ({i['floor_min']:.2f} mm)" for i in infos if i["floor_min"] < 1.0]
            if thin:
                warns.append("less than 1 mm of hub left behind the seat landing: " + ", ".join(thin))
            nohole = [i["name"] for i in infos if 0.0 < i["hole_length"] <= 2.0 + 1e-9]
            if nohole:
                warns.append("screw hole misses the hub: " + ", ".join(nohole))
            entry("seats", "cut", t0, vol, nv, "; ".join(warns) or None, seats=infos, copies=len(tools),
                  fuzzy=info.get("fuzzy"), strategy=info.get("strategy"), check_error=info.get("error"))
            body, vol = new, nv

    t0 = time.perf_counter()
    sols = solids_of(body)
    body = _pack_solids(sols)
    if not is_valid(body):
        raise CadBuildError(name, "hub", "hub solid is invalid")
    warning = None
    if len(sols) > 1:
        pieces = ", ".join(f"{volume_mm3(x):.1f} mm3 at {[round(c, 1) for c in centre_of_mass(x)]}" for x in sols[:6])
        warning = f"hub is {len(sols)} separate solids ({pieces})"
    entry("<clean>", "clean", t0, vol, vol, warning, pieces=len(sols))
    return _to_cq(body), report


def build_hub(spec: Dict[str, Any]) -> cq.Shape:
    """Hub solid (SPEC 3.3) in hub-local coordinates."""
    return _build_hub(spec)[0]


# ----------------------------------------------------------------------------------------------
# placement
# ----------------------------------------------------------------------------------------------
def _placement_matrix(placement: Optional[Dict[str, Any]]) -> np.ndarray:
    """4x4 local -> world matrix. Columns are the world directions of local x, y, z and the origin."""
    m = np.eye(4)
    if not placement:
        return m
    o = np.asarray(placement.get("origin", (0, 0, 0)), float).ravel()
    x = np.asarray(placement.get("x", (1, 0, 0)), float).ravel()
    y = np.asarray(placement.get("y", (0, 1, 0)), float).ravel()
    z = np.asarray(placement.get("z", (0, 0, 1)), float).ravel()
    r = np.column_stack([x, y, z])
    if r.shape != (3, 3) or o.size != 3 or not np.all(np.isfinite(r)) or not np.all(np.isfinite(o)):
        raise ValueError(f"bad placement {placement!r}")
    if np.max(np.abs(r.T @ r - np.eye(3))) > 1e-4 or np.linalg.det(r) < 0.5:
        raise ValueError("placement x, y, z must be orthonormal and right-handed")
    # remove residual round-off so OCC gets an exact rotation
    uu, _, vt = np.linalg.svd(r)
    m[:3, :3] = uu @ vt
    m[:3, 3] = o
    return m


def _location(placement: Optional[Dict[str, Any]]) -> cq.Location:
    m = _placement_matrix(placement)
    tr = gp_Trsf()
    tr.SetValues(
        m[0, 0], m[0, 1], m[0, 2], m[0, 3],
        m[1, 0], m[1, 1], m[1, 2], m[1, 3],
        m[2, 0], m[2, 1], m[2, 2], m[2, 3],
    )
    return cq.Location(TopLoc_Location(tr))


def place(shape, placement: Optional[Dict[str, Any]]) -> cq.Shape:
    """Part-local shape -> world coordinates (a located copy; geometry is shared, not duplicated)."""
    sh = shape if isinstance(shape, cq.Shape) else _to_cq(shape)
    return sh.moved(_location(placement))


# ----------------------------------------------------------------------------------------------
# cache / build_all
# ----------------------------------------------------------------------------------------------
_CACHE: Dict[str, cq.Shape] = {}
_REPORTS: Dict[str, List[Dict[str, Any]]] = {}
_CACHE_MAX = 256
_STATS = {"hits": 0, "misses": 0}
_LOCK = threading.RLock()


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def geometry_key(spec: Dict[str, Any]) -> str:
    """Stable hash of the name-independent geometry of a spec (kind, features, hub block)."""
    geo = {
        "hub": spec.get("hub") if spec.get("kind") == "hub" else None,
        "features": None if spec.get("kind") == "hub" else spec.get("features"),
        "is_hub": spec.get("kind") == "hub",
    }
    txt = json.dumps(geo, sort_keys=True, default=_jsonable, separators=(",", ":"))
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()
        _REPORTS.clear()
        _STATS["hits"] = _STATS["misses"] = 0


def cache_info() -> Dict[str, int]:
    with _LOCK:
        return {"hits": _STATS["hits"], "misses": _STATS["misses"], "size": len(_CACHE)}


def get_shape(spec: Dict[str, Any]) -> cq.Shape:
    """Cached local shape of one spec (built on first use)."""
    key = geometry_key(spec)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit is not None:
            _STATS["hits"] += 1
            return hit
        shape, report = build_part_with_report(spec)
        _STATS["misses"] += 1
        if len(_CACHE) >= _CACHE_MAX:
            for old in list(_CACHE)[: _CACHE_MAX // 4]:
                _CACHE.pop(old, None)
                _REPORTS.pop(old, None)
        _CACHE[key] = shape
        _REPORTS[key] = report
        return shape


def get_report(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build report of a spec (builds it if needed)."""
    get_shape(spec)
    with _LOCK:
        return _REPORTS.get(geometry_key(spec), [])


def build_all(specs: Iterable[Dict[str, Any]], progress: Optional[Callable[[int, int, str], None]] = None) -> Dict[str, cq.Shape]:
    """Build every spec -> {name: local shape}. Unchanged geometry comes from the in-memory cache.

    progress(done, total, name) is called after each part."""
    specs = list(specs)
    out: Dict[str, cq.Shape] = {}
    for i, spec in enumerate(specs):
        name = str(spec["name"])
        if name in out:
            raise ValueError(f"duplicate part name '{name}'")
        out[name] = get_shape(spec)
        if progress is not None:
            progress(i + 1, len(specs), name)
    return out


# ----------------------------------------------------------------------------------------------
# tessellation
# ----------------------------------------------------------------------------------------------
def _as_shape(spec_or_shape) -> cq.Shape:
    if isinstance(spec_or_shape, dict):
        return get_shape(spec_or_shape)
    if isinstance(spec_or_shape, cq.Shape):
        return spec_or_shape
    return _to_cq(spec_or_shape)


def tessellate(spec_or_shape, tol: float = 0.15, ang: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
    """Triangle mesh of a spec (local coords) or of a shape (in its own coords).

    Returns (vertices float32 (n, 3), triangles uint32 (m, 3)); triangles are wound outward.
    Vertices are per-face (not welded across face boundaries), which keeps sharp edges sharp."""
    shape = _as_shape(spec_or_shape)
    topo = shape.wrapped
    with _LOCK:
        BRepMesh_IncrementalMesh(topo, float(tol), False, float(ang), True)
        verts: List[np.ndarray] = []
        tris: List[np.ndarray] = []
        base = 0
        exp = TopExp_Explorer(topo, TopAbs_FACE)
        while exp.More():
            face = TopoDS.Face_s(exp.Current())
            exp.Next()
            loc = TopLoc_Location()
            poly = BRep_Tool.Triangulation_s(face, loc)
            if poly is None:
                continue
            nn, nt = poly.NbNodes(), poly.NbTriangles()
            if nn == 0 or nt == 0:
                continue
            trsf = loc.Transformation()
            ident = loc.IsIdentity()
            v = np.empty((nn, 3), dtype=np.float64)
            for i in range(1, nn + 1):
                p = poly.Node(i)
                if not ident:
                    p = p.Transformed(trsf)
                v[i - 1, 0] = p.X()
                v[i - 1, 1] = p.Y()
                v[i - 1, 2] = p.Z()
            t = np.empty((nt, 3), dtype=np.int64)
            for i in range(1, nt + 1):
                t[i - 1] = poly.Triangle(i).Get()
            t -= 1
            if face.Orientation() == TopAbs_REVERSED:
                t = t[:, [0, 2, 1]]
            verts.append(v)
            tris.append(t + base)
            base += nn
    if not verts:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint32)
    return np.vstack(verts).astype(np.float32), np.vstack(tris).astype(np.uint32)


def mesh_payload(specs: Iterable[Dict[str, Any]], tol: float = 0.15, ang: float = 0.3) -> List[Dict[str, Any]]:
    """Viewer payload: per part name, kind, role, placement and base64 of the float32 xyz / uint32 index arrays
    (little-endian, C order, local coordinates)."""
    out = []
    for spec in specs:
        v, t = tessellate(spec, tol, ang)
        out.append(
            {
                "name": spec["name"],
                "kind": spec.get("kind"),
                "role": spec.get("role"),
                "placement": json.loads(json.dumps(spec.get("placement"), default=_jsonable)),
                "n_vertices": int(v.shape[0]),
                "n_triangles": int(t.shape[0]),
                "vertices_b64": base64.b64encode(np.ascontiguousarray(v, "<f4").tobytes()).decode("ascii"),
                "triangles_b64": base64.b64encode(np.ascontiguousarray(t, "<u4").tobytes()).decode("ascii"),
            }
        )
    return out


# ----------------------------------------------------------------------------------------------
# checks
# ----------------------------------------------------------------------------------------------
def _bbox_gap(ba, bb) -> float:
    """Distance between two axis-aligned boxes (0 if they overlap)."""
    d = [max(ba[0][k] - bb[1][k], bb[0][k] - ba[1][k], 0.0) for k in range(3)]
    return math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)


def interference_detail(shape_a_world, shape_b_world) -> Dict[str, Any]:
    """Overlap of two shapes given in the same (world) coordinates.

    Returns {"volume": mm^3, "bbox": ((xmin, ymin, zmin), (xmax, ymax, zmax)) or None, "centre": [x, y, z] or
    None, "pieces": number of separate common solids, "piece_list": [{"volume", "bbox", "centre"}, ...]
    (largest first)}."""
    a, b = _wrapped(shape_a_world), _wrapped(shape_b_world)
    empty = {"volume": 0.0, "bbox": None, "centre": None, "pieces": 0, "piece_list": []}
    if _bbox_gap(bbox(a), bbox(b)) > 0:
        return empty
    last: Optional[Exception] = None
    # never fuzzy 0 here: a foot resting in its pocket has faces coincident to within the 1e-4 mm rounding
    # of the specs, and an exact intersection of such faces can run for minutes
    for fz in (FUZZY, FUZZY_RETRY[0], FUZZY_RETRY[1]):
        try:
            res = _boolean("common", a, [b], fz)
        except _GEOM_ERRORS as exc:
            last = exc
            continue
        pieces = []
        for sol in solids_of(res):
            v = volume_mm3(sol)
            if v > 1e-9:
                pieces.append({"volume": v, "bbox": bbox(sol), "centre": list(centre_of_mass(sol))})
        if not pieces:
            return empty
        pieces.sort(key=lambda d: -d["volume"])
        total = sum(d["volume"] for d in pieces)
        lo = [min(d["bbox"][0][k] for d in pieces) for k in range(3)]
        hi = [max(d["bbox"][1][k] for d in pieces) for k in range(3)]
        centre = [sum(d["centre"][k] * d["volume"] for d in pieces) / total for k in range(3)]
        return {"volume": total, "bbox": (tuple(lo), tuple(hi)), "centre": centre, "pieces": len(pieces),
                "piece_list": pieces}
    raise RuntimeError(f"interference check failed: {last}")


def interference(shape_a_world, shape_b_world) -> float:
    """Common volume (mm^3) of two shapes given in the same (world) coordinates."""
    return float(interference_detail(shape_a_world, shape_b_world)["volume"])


def min_distance(shape_a_world, shape_b_world) -> float:
    """Smallest distance (mm) between two shapes; 0 when they touch or overlap."""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape

    dss = BRepExtrema_DistShapeShape(_wrapped(shape_a_world), _wrapped(shape_b_world))
    if not dss.IsDone():
        raise RuntimeError("distance computation failed")
    return float(dss.Value())


def _pair_category(a: Dict[str, Any], b: Dict[str, Any]) -> str:
    ka, kb = sorted((str(a.get("kind")), str(b.get("kind"))))
    if (ka, kb) == ("arm", "cup"):
        sa, sb = str(a["name"]).split("_", 1)[-1], str(b["name"]).split("_", 1)[-1]
        return "cup-own-arm" if sa == sb else "cup-other-arm"
    return f"{ka}-{kb}"


def assembly_interference(
    specs: Iterable[Dict[str, Any]],
    min_volume: float = 1.0,
    kinds: Sequence[str] = ("hub", "arm", "cup", "puck"),
    progress: Optional[Callable[[int, int, str], None]] = None,
) -> List[Dict[str, Any]]:
    """Overlaps between the placed parts (world coordinates), every pair of parts of the given kinds.

    Returns one dict per pair whose common volume exceeds ``min_volume`` mm^3, largest first:
    {"a", "b", "category" ("arm-hub", "cup-own-arm", "cup-other-arm", "cup-hub", "arm-arm", "cup-cup", ...),
     "volume", "bbox", "centre" (world), "pieces", "piece_list",
     "centre_in_a", "centre_in_b" (the overlap centre in each part's local coordinates),
     "bbox_in_a" (local box, in a, of the corner points of the world bbox)}.
    The coupon is left out by default: it is not part of the assembly."""
    specs = [sp for sp in specs if sp.get("kind") in kinds]
    shapes = build_all(specs)
    world = {sp["name"]: place(shapes[sp["name"]], sp.get("placement")) for sp in specs}
    boxes = {n: bbox(w) for n, w in world.items()}
    mats = {sp["name"]: _placement_matrix(sp.get("placement")) for sp in specs}
    pairs = [(specs[i], specs[j]) for i in range(len(specs)) for j in range(i + 1, len(specs))]
    out = []
    for k, (sa, sb) in enumerate(pairs):
        na, nb = sa["name"], sb["name"]
        if progress is not None:
            progress(k + 1, len(pairs), f"{na} / {nb}")
        if _bbox_gap(boxes[na], boxes[nb]) > 0:
            continue
        det = interference_detail(world[na], world[nb])
        if det["volume"] <= min_volume:
            continue
        c = np.asarray(det["centre"], float)

        def local(m, pts):
            pts = np.atleast_2d(np.asarray(pts, float))
            return (pts - m[:3, 3]) @ m[:3, :3]

        lo, hi = np.asarray(det["bbox"][0]), np.asarray(det["bbox"][1])
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        la = local(mats[na], corners)
        det.update(
            {
                "a": na,
                "b": nb,
                "category": _pair_category(sa, sb),
                "centre_in_a": local(mats[na], c)[0].tolist(),
                "centre_in_b": local(mats[nb], c)[0].tolist(),
                "bbox_in_a": (la.min(axis=0).tolist(), la.max(axis=0).tolist()),
            }
        )
        out.append(det)
    out.sort(key=lambda d: -d["volume"])
    return out


# ----------------------------------------------------------------------------------------------
# export
# ----------------------------------------------------------------------------------------------
def _safe_name(name: str) -> str:
    return "".join(c if (c.isalnum() or c in "-_.") else "_" for c in str(name))


def export_step_assembly(
    specs: Iterable[Dict[str, Any]],
    path: str,
    extra_shapes=None,
    assembly_name: str = "HelmetPusher",
    share_identical: bool = False,
) -> str:
    """One STEP file with every part as a named product at its world placement.

    extra_shapes: {name: shape} or [(name, shape)] already in world coordinates (e.g. helmet context solids).
    share_identical=False (default) writes one product per part, each under its own name, so the
    SolidWorks tree reads Arm_Fz, Cup_Fz, ...; True lets parts with identical geometry share one
    product definition (named after the first of them; the instances keep their own names)."""
    specs = list(specs)
    shapes = build_all(specs)
    assy = cq.Assembly(name=assembly_name)
    seen: Dict[str, cq.Shape] = {}
    for spec in specs:
        name = str(spec["name"])
        key = geometry_key(spec)
        shape = shapes[name]
        if key in seen:
            shape = seen[key] if share_identical else _to_cq(BRepBuilderAPI_Copy(shape.wrapped).Shape())
        else:
            seen[key] = shape
        rgb = ROLE_COLORS.get(spec.get("role"), (0.8, 0.8, 0.8))
        assy.add(shape, name=name, loc=_location(spec.get("placement")), color=cq.Color(*rgb))
    if extra_shapes:
        items = extra_shapes.items() if isinstance(extra_shapes, dict) else extra_shapes
        for name, shp in items:
            sh = shp if isinstance(shp, cq.Shape) else _to_cq(shp)
            assy.add(sh, name=str(name), color=cq.Color(0.55, 0.6, 0.65, 0.5))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with _LOCK:
        ok = cq.occ_impl.exporters.assembly.exportAssembly(assy, str(path))
    if not ok or not os.path.exists(path):
        raise RuntimeError(f"STEP assembly export to {path} failed")
    return str(path)


def _rename_step_products(writer, name: str) -> None:
    """Give every PRODUCT of a STEP model exactly this name (OCC appends a running number to the name
    taken from write.step.product.name after the first file written in a process)."""
    try:
        from OCP.StepBasic import StepBasic_Product
        from OCP.TCollection import TCollection_HAsciiString

        model = writer.Model()
        for i in range(1, model.NbEntities() + 1):
            ent = model.Value(i)
            if ent.DynamicType().Name() == "StepBasic_Product":
                prod = ent if isinstance(ent, StepBasic_Product) else StepBasic_Product.DownCast_s(ent)
                prod.SetName(TCollection_HAsciiString(name))
                prod.SetId(TCollection_HAsciiString(name))
    except Exception:  # pragma: no cover - naming is cosmetic; never lose the export over it
        pass


def export_step_parts(specs: Iterable[Dict[str, Any]], out_dir: str) -> List[str]:
    """One STEP file per part (<name>.step) in part-local coordinates; the product is named after the part."""
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer

    specs = list(specs)
    shapes = build_all(specs)
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    with _LOCK:
        for spec in specs:
            name = str(spec["name"])
            path = os.path.join(out_dir, _safe_name(name) + ".step")
            Interface_Static.SetCVal_s("write.step.product.name", name)
            Interface_Static.SetCVal_s("write.step.unit", "MM")
            Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
            writer = STEPControl_Writer()
            try:
                writer.Transfer(shapes[name].wrapped, STEPControl_AsIs)
                _rename_step_products(writer, name)
                status = writer.Write(path)
            finally:
                Interface_Static.SetCVal_s("write.step.product.name", "Open CASCADE STEP translator")
            if status != IFSelect_RetDone:
                raise RuntimeError(f"STEP export of '{name}' failed")
            paths.append(path)
    return paths


def _rotation_to_z(up) -> np.ndarray:
    """Rotation matrix R with R @ up == +Z (smallest rotation)."""
    u = np.asarray(up if up is not None else (0, 0, 1), float).ravel()
    n = float(np.linalg.norm(u))
    if u.size != 3 or not np.isfinite(n) or n < 1e-9:
        raise ValueError(f"bad print up direction {up!r}")
    u = u / n
    z = np.array([0.0, 0.0, 1.0])
    c = float(u @ z)
    if c > 1 - 1e-12:
        return np.eye(3)
    if c < -1 + 1e-12:
        return np.diag([1.0, -1.0, -1.0])     # half turn about X
    v = np.cross(u, z)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * (1.0 / (1.0 + c))


def _write_binary_stl(path: str, v: np.ndarray, t: np.ndarray, header: str = "") -> None:
    tri = v[t]                                                # (m, 3, 3)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(nrm, axis=1)
    nrm = nrm / np.where(ln > 0, ln, 1.0)[:, None]
    rec = np.zeros(len(t), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"] = nrm
    rec["v"] = tri
    with open(path, "wb") as fh:
        fh.write(header.encode("ascii", "replace")[:80].ljust(80, b" "))
        fh.write(struct.pack("<I", len(t)))
        fh.write(rec.tobytes())


def export_stl_parts(specs: Iterable[Dict[str, Any]], out_dir: str, tol: float = 0.05, ang: float = 0.2) -> List[str]:
    """One binary STL per part (<name>.stl), rotated so spec["print"]["up"] is +Z and resting on z = 0."""
    specs = list(specs)
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for spec in specs:
        name = str(spec["name"])
        v, t = tessellate(spec, tol, ang)
        if len(t) == 0:
            raise RuntimeError(f"part '{name}' produced an empty mesh")
        rot = _rotation_to_z((spec.get("print") or {}).get("up"))
        v = v.astype(np.float64) @ rot.T
        v[:, 2] -= v[:, 2].min()
        path = os.path.join(out_dir, _safe_name(name) + ".stl")
        _write_binary_stl(path, v.astype(np.float32), t, header=f"{name} (mm)")
        paths.append(path)
    return paths
