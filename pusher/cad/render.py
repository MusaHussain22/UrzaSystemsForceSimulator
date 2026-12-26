"""Software renderer for checking the CAD output without a GPU.

render_views(specs, out_png, views=("top", "front", "right", "iso"), ...) draws shaded orthographic
views of the placed assembly (world coordinates) with a small numpy z-buffer and writes one PNG.

World frame (docs/SPEC.md): X = wearer's right, Y = front, Z = up.

    view        camera looks along      screen right   screen up
    top         -Z (from above)         +X             +Y
    bottom      +Z (from the head)      -X             +Y
    front       -Y (from the front)     -X             +Z
    back        +Y (from behind)        +X             +Z
    right       -X (from the right)     +Y             +Z
    left        +X (from the left)      -Y             +Z
    iso         from front-right-top
    iso_under   from front-right-below (shows the arms and cups under the hub)

A view may also be given as a 3-vector: the direction the camera looks along.

Command line:  python -m pusher.cad.render out.png [view ...]
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import build as B

__all__ = ["render_views", "render_meshes", "world_meshes", "VIEWS", "KIND_COLORS"]

View = Union[str, Sequence[float]]

# name -> (look direction, up hint)
VIEWS: Dict[str, Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = {
    "top": ((0, 0, -1), (0, 1, 0)),
    "bottom": ((0, 0, 1), (0, 1, 0)),
    "front": ((0, -1, 0), (0, 0, 1)),
    "back": ((0, 1, 0), (0, 0, 1)),
    "right": ((-1, 0, 0), (0, 0, 1)),
    "left": ((1, 0, 0), (0, 0, 1)),
    "iso": ((-1, -1, -0.8), (0, 0, 1)),
    "iso_under": ((-1, -1, 0.9), (0, 0, 1)),
}

KIND_COLORS: Dict[str, Tuple[float, float, float]] = {
    "hub": (0.74, 0.78, 0.84),
    "arm": (0.96, 0.60, 0.20),
    "cup": (0.30, 0.62, 0.80),
    "puck": (0.45, 0.75, 0.45),
    "coupon": (0.85, 0.80, 0.45),
}


def _camera(view: View) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """(right, up, look, label): orthonormal camera axes in world coordinates."""
    if isinstance(view, str):
        if view not in VIEWS:
            raise ValueError(f"unknown view '{view}' (known: {', '.join(VIEWS)})")
        look, up = VIEWS[view]
        label = view
    else:
        look, up = tuple(float(c) for c in view), (0.0, 0.0, 1.0)
        label = "look " + ",".join(f"{c:g}" for c in look)
    look = np.asarray(look, float)
    look = look / np.linalg.norm(look)
    up = np.asarray(up, float)
    if abs(float(up @ look)) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(look, up)
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    return right, up, look, label


def world_meshes(
    specs: Iterable[Dict[str, Any]],
    parts: Optional[Sequence[str]] = None,
    kinds: Optional[Sequence[str]] = ("hub", "arm", "cup", "puck"),
    tol: float = 0.08,
    ang: float = 0.25,
) -> List[Dict[str, Any]]:
    """[{name, kind, vertices (n,3) float64 world, triangles (m,3)}] for the selected parts.

    parts: names to draw (overrides kinds). kinds: part kinds to draw (None = all); the coupon is left
    out by default because it is not part of the assembly."""
    out = []
    for spec in specs:
        if parts is not None:
            if spec["name"] not in parts:
                continue
        elif kinds is not None and spec.get("kind") not in kinds:
            continue
        v, t = B.tessellate(spec, tol, ang)
        m = B._placement_matrix(spec.get("placement"))
        vw = v.astype(np.float64) @ m[:3, :3].T + m[:3, 3]
        out.append({"name": spec["name"], "kind": spec.get("kind"), "vertices": vw, "triangles": t.astype(np.int64)})
    return out


def _rasterize(px: np.ndarray, py: np.ndarray, depth: np.ndarray, tris: np.ndarray, width: int, height: int):
    """Z-buffer. px, py: vertex pixel coordinates (y down), depth: smaller = nearer.
    Returns (zbuf (H, W) float32 with inf where empty, idbuf (H, W) int32 triangle index or -1)."""
    zbuf = np.full(width * height, np.inf, dtype=np.float32)
    idbuf = np.full(width * height, -1, dtype=np.int32)
    x = px[tris]
    y = py[tris]
    z = depth[tris]
    minx = np.clip(np.floor(x.min(axis=1)).astype(np.int64), 0, width - 1)
    maxx = np.clip(np.floor(x.max(axis=1)).astype(np.int64), 0, width - 1)
    miny = np.clip(np.floor(y.min(axis=1)).astype(np.int64), 0, height - 1)
    maxy = np.clip(np.floor(y.max(axis=1)).astype(np.int64), 0, height - 1)
    det = (y[:, 1] - y[:, 2]) * (x[:, 0] - x[:, 2]) + (x[:, 2] - x[:, 1]) * (y[:, 0] - y[:, 2])
    on_screen = (x.max(axis=1) >= 0) & (x.min(axis=1) < width) & (y.max(axis=1) >= 0) & (y.min(axis=1) < height)
    ok = on_screen & (np.abs(det) > 1e-12)
    size = np.maximum(maxx - minx, maxy - miny) + 1
    bucket = np.ceil(np.log2(np.maximum(size, 1))).astype(np.int64)
    for b in np.unique(bucket[ok]):
        s = int(2 ** b)
        idx = np.nonzero(ok & (bucket == b))[0]
        chunk = max(1, 1_500_000 // (s * s))
        offs = np.arange(s)
        for c0 in range(0, len(idx), chunk):
            ii = idx[c0 : c0 + chunk]
            ox = minx[ii][:, None, None] + offs[None, None, :]           # (n, 1, s)
            oy = miny[ii][:, None, None] + offs[None, :, None]           # (n, s, 1)
            cx = ox + 0.5
            cy = oy + 0.5
            x0, x1, x2 = (x[ii, k][:, None, None] for k in range(3))
            y0, y1, y2 = (y[ii, k][:, None, None] for k in range(3))
            d = det[ii][:, None, None]
            w0 = ((y1 - y2) * (cx - x2) + (x2 - x1) * (cy - y2)) / d
            w1 = ((y2 - y0) * (cx - x2) + (x0 - x2) * (cy - y2)) / d
            w2 = 1.0 - w0 - w1
            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            inside &= (ox <= maxx[ii][:, None, None]) & (oy <= maxy[ii][:, None, None])
            if not inside.any():
                continue
            dz = (w0 * z[ii, 0][:, None, None] + w1 * z[ii, 1][:, None, None] + w2 * z[ii, 2][:, None, None])[inside]
            pix = np.broadcast_to(oy * width + ox, inside.shape)[inside]
            tid = np.broadcast_to(ii[:, None, None], inside.shape)[inside]
            order = np.argsort(-dz, kind="stable")                      # far first: the nearest is written last
            pix, dz, tid = pix[order], dz[order], tid[order]
            keep = dz < zbuf[pix]
            zbuf[pix[keep]] = dz[keep]
            idbuf[pix[keep]] = tid[keep]
    return zbuf.reshape(height, width), idbuf.reshape(height, width)


def _render_one(
    meshes: Sequence[Dict[str, Any]],
    view: View,
    size: int,
    colors: Dict[str, Tuple[float, float, float]],
    focus: Optional[Tuple[Sequence[float], float]],
    supersample: int,
    background: Tuple[float, float, float],
) -> Tuple[np.ndarray, str, float]:
    """(image (h, w, 3) float in 0..1, label, mm per output pixel)."""
    right, up, look, label = _camera(view)
    verts = np.vstack([m["vertices"] for m in meshes])
    tris, part_of_tri, base = [], [], 0
    for k, m in enumerate(meshes):
        tris.append(m["triangles"] + base)
        part_of_tri.append(np.full(len(m["triangles"]), k, dtype=np.int64))
        base += len(m["vertices"])
    tris = np.vstack(tris)
    part_of_tri = np.concatenate(part_of_tri)

    sx, sy, sz = verts @ right, verts @ up, verts @ look
    if focus is not None:
        c = np.asarray(focus[0], float)
        r = float(focus[1])
        x0, x1, y0, y1 = c @ right - r, c @ right + r, c @ up - r, c @ up + r
    else:
        pad = 0.03 * max(float(np.ptp(sx)), float(np.ptp(sy)), 1e-6)
        x0, x1, y0, y1 = sx.min() - pad, sx.max() + pad, sy.min() - pad, sy.max() + pad
    ss = max(1, int(supersample))
    scale = size * ss / max(x1 - x0, y1 - y0)                 # pixels per mm (supersampled)
    width = max(ss, int(math.ceil((x1 - x0) * scale / ss)) * ss)
    height = max(ss, int(math.ceil((y1 - y0) * scale / ss)) * ss)
    px = (sx - x0) * scale
    py = (y1 - sy) * scale
    zbuf, idbuf = _rasterize(px, py, sz, tris, width, height)

    # flat shading in camera space
    p = verts[tris]
    nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    ln = np.linalg.norm(nrm, axis=1)
    nrm = nrm / np.where(ln > 0, ln, 1.0)[:, None]
    light = -look + 0.45 * up - 0.35 * right                  # over the camera's left shoulder
    light /= np.linalg.norm(light)
    lam = np.abs(nrm @ light)
    facing = np.abs(nrm @ -look)
    shade = 0.30 + 0.55 * lam + 0.15 * facing
    base_rgb = np.array([colors.get(m["name"], colors.get(m["kind"], (0.8, 0.8, 0.8))) for m in meshes], float)
    tri_rgb = np.clip(base_rgb[part_of_tri] * shade[:, None], 0.0, 1.0)

    hit = idbuf >= 0
    img = np.empty((height, width, 3), dtype=np.float32)
    img[:] = np.asarray(background, np.float32)
    img[hit] = tri_rgb[idbuf[hit]]

    # outlines: part boundaries, depth steps and creases
    part_px = np.where(hit, part_of_tri[np.clip(idbuf, 0, None)], -1)
    npx = np.zeros((height, width, 3), dtype=np.float32)
    npx[hit] = nrm[idbuf[hit]]
    zf = np.where(hit, zbuf, 1e9)
    edge = np.zeros((height, width), dtype=bool)
    step = 0.5 + 2.5 / scale * ss                             # mm of depth jump that counts as an edge
    for axis in (0, 1):
        a = [slice(None), slice(None)]
        b = [slice(None), slice(None)]
        a[axis], b[axis] = slice(0, -1), slice(1, None)
        a, b = tuple(a), tuple(b)
        e = part_px[a] != part_px[b]
        e |= np.abs(zf[a] - zf[b]) > step
        e |= (npx[a] * npx[b]).sum(axis=-1) < 0.86         # > ~30 deg between neighbouring facets
        e &= hit[a] | hit[b]
        edge[a] |= e
    if ss > 1:                                                 # keep lines about one output pixel wide
        grown = edge.copy()
        grown[1:, :] |= edge[:-1, :]
        grown[:, 1:] |= edge[:, :-1]
        edge = grown
    img[edge] *= 0.25
    if ss > 1:
        img = img.reshape(height // ss, ss, width // ss, ss, 3).mean(axis=(1, 3))
    return img, label, ss / scale


def render_meshes(
    meshes: Sequence[Dict[str, Any]],
    out_png: str,
    views: Sequence[View] = ("top", "front", "right", "iso"),
    size: int = 760,
    colors: Optional[Dict[str, Tuple[float, float, float]]] = None,
    focus: Optional[Tuple[Sequence[float], float]] = None,
    title: Optional[str] = None,
    supersample: int = 2,
    background: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> str:
    """Draw world-coordinate meshes ([{name, kind, vertices, triangles}]) from several views into one PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not meshes:
        raise ValueError("nothing to render")
    cols = dict(KIND_COLORS)
    cols.update(colors or {})
    views = list(views)
    n = len(views)
    ncol = 1 if n == 1 else 2
    nrow = int(math.ceil(n / ncol))
    images = [_render_one(meshes, v, size, cols, focus, supersample, background) for v in views]
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.4 * ncol, 6.4 * nrow), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (img, label, mm_px) in zip(axes.ravel(), images):
        ax.imshow(img, interpolation="antialiased")
        ax.set_title(f"{label}   ({img.shape[1] * mm_px:.0f} x {img.shape[0] * mm_px:.0f} mm)", fontsize=11)
        # 10 mm scale bar
        bar = 10.0 / mm_px
        x0, y0 = 0.03 * img.shape[1], 0.97 * img.shape[0]
        ax.plot([x0, x0 + bar], [y0, y0], color="k", lw=2, solid_capstyle="butt")
        ax.text(x0 + bar / 2, y0 - 0.012 * img.shape[0], "10 mm", ha="center", va="bottom", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
    else:
        fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


def render_views(
    specs: Iterable[Dict[str, Any]],
    out_png: str,
    views: Sequence[View] = ("top", "front", "right", "iso"),
    parts: Optional[Sequence[str]] = None,
    kinds: Optional[Sequence[str]] = ("hub", "arm", "cup", "puck"),
    size: int = 760,
    colors: Optional[Dict[str, Tuple[float, float, float]]] = None,
    focus: Optional[Tuple[Sequence[float], float]] = None,
    title: Optional[str] = None,
    tol: float = 0.08,
    supersample: int = 2,
) -> str:
    """Shaded orthographic views of the placed assembly -> one PNG (returns its path).

    specs:  PartSpecs (built through the cad cache).
    views:  names from VIEWS or look-direction vectors; drawn in a 2-column grid.
    parts:  only these part names; otherwise every part whose kind is in ``kinds``.
    colors: {part name or kind: (r, g, b)} overrides of KIND_COLORS.
    focus:  (world point, radius mm): zoom on that region instead of fitting everything.
    size:   pixels along the longer side of each view."""
    meshes = world_meshes(specs, parts=parts, kinds=kinds, tol=tol)
    return render_meshes(meshes, out_png, views=views, size=size, colors=colors, focus=focus, title=title,
                         supersample=supersample)


if __name__ == "__main__":  # pragma: no cover
    import sys

    from pusher.design import build_design

    out = sys.argv[1] if len(sys.argv) > 1 else "cad_views.png"
    vs = sys.argv[2:] or ["top", "front", "right", "iso"]
    print(render_views(build_design()["parts"], out, views=vs))
