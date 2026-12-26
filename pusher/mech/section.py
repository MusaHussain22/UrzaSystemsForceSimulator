"""Cross-section properties of a printed arm.

The arm section is a rectangle, ``b`` wide (the extrusion / print-"up" direction, out of the
arm plane) and ``t`` thick (in the arm plane, the bending direction), with an optional
rectangular wire groove ``w`` wide and ``d`` deep cut into the middle of the width on ONE of
the two faces that bound the thickness::

            b
      <------------->
      +----+   +----+   ^   <- grooved face  (y = +t/2)
      |    | w |    |   |
      |    +---+    |   | t        y ^
      |      d      |   |            |
      +-------------+   v   <- plain face    (y = -t/2)

Bending is about the axis parallel to ``b`` (the neutral axis runs across the width).

All functions broadcast over numpy arrays, so per-element ``t`` / ``b`` work directly.
Units: mm, mm^2, mm^4.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

import numpy as np

__all__ = ["SectionProps", "section_properties", "rect_properties"]


@dataclass(frozen=True)
class SectionProps:
    """Section properties (each a float or an array, depending on the inputs).

    area       net area A
    y_c        centroid shift from mid-thickness, measured positive TOWARD the grooved face.
               It is <= 0 when there is a groove (the centroid moves away from the groove)
               and exactly 0 for a plain rectangle.
    I          second moment of area about the centroidal bending axis
    c_groove   distance centroid -> grooved face  (= t/2 - y_c)
    c_plain    distance centroid -> plain face    (= t/2 + y_c)
    c_max      the larger of the two (use for a conservative extreme-fibre strain)
    I_gross    b t^3 / 12 of the un-grooved rectangle, for reference
    """

    area: Any
    y_c: Any
    I: Any
    c_groove: Any
    c_plain: Any
    c_max: Any
    I_gross: Any

    # convenience -----------------------------------------------------------------
    @property
    def section_modulus(self):
        """Elastic section modulus I / c_max."""
        return self.I / self.c_max

    @property
    def stiffness_ratio(self):
        """I / I_gross: how much bending stiffness the groove costs."""
        return self.I / self.I_gross

    def as_dict(self) -> dict:
        def f(v):
            a = np.asarray(v)
            return float(a) if a.ndim == 0 else a.tolist()

        return {k: f(getattr(self, k)) for k in
                ("area", "y_c", "I", "c_groove", "c_plain", "c_max", "I_gross")}


def rect_properties(b, t) -> SectionProps:
    """Plain rectangle: A = b t, I = b t^3 / 12, c = t / 2."""
    return section_properties(b, t, None)


def section_properties(b, t, groove: Optional[Mapping[str, float]] = None) -> SectionProps:
    """Properties of a ``b`` x ``t`` rectangle with an optional groove ``{"w":.., "d":..}``.

    Hand formulas (y measured from mid-thickness, positive toward the grooved face)::

        A   = b t - w d
        y_g = t/2 - d/2                       (centroid of the removed rectangle)
        y_c = -(w d) y_g / A
        I   = b t^3/12 + b t y_c^2  -  [ w d^3/12 + w d (y_g - y_c)^2 ]

    A groove with w <= 0 or d <= 0 is treated as "no groove". Raises ValueError if the groove
    does not fit (w >= b or d >= t) or if b, t are not positive.
    """
    b_a = np.asarray(b, dtype=float)
    t_a = np.asarray(t, dtype=float)
    if np.any(~np.isfinite(b_a)) or np.any(~np.isfinite(t_a)) or np.any(b_a <= 0) or np.any(t_a <= 0):
        raise ValueError("section width b and thickness t must be finite and > 0")

    w = d = 0.0
    if groove:
        w = float(groove.get("w", 0.0) or 0.0)
        d = float(groove.get("d", 0.0) or 0.0)
        if w <= 0.0 or d <= 0.0:
            w = d = 0.0
    if w > 0.0:
        if np.any(w >= b_a):
            raise ValueError(f"groove width {w} must be smaller than the section width b")
        if np.any(d >= t_a):
            raise ValueError(f"groove depth {d} must be smaller than the section thickness t")

    a_gross = b_a * t_a
    i_gross = b_a * t_a ** 3 / 12.0
    a_cut = w * d
    area = a_gross - a_cut
    y_g = t_a / 2.0 - d / 2.0
    y_c = -(a_cut * y_g) / area
    inertia = i_gross + a_gross * y_c ** 2 - (w * d ** 3 / 12.0 + a_cut * (y_g - y_c) ** 2)
    c_groove = t_a / 2.0 - y_c
    c_plain = t_a / 2.0 + y_c
    c_max = np.maximum(c_groove, c_plain)

    def out(v):
        v = np.asarray(v, dtype=float)
        return float(v) if v.ndim == 0 else v

    return SectionProps(area=out(area), y_c=out(y_c), I=out(inertia), c_groove=out(c_groove),
                        c_plain=out(c_plain), c_max=out(c_max), I_gross=out(i_gross))
