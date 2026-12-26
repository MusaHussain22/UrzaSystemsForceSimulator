"""Section properties of the grooved arm section against hand calculation."""
import numpy as np
import pytest

from pusher.mech.section import rect_properties, section_properties


def test_plain_rectangle():
    sp = rect_properties(12.0, 2.0)
    assert (sp.area, sp.I, sp.y_c, sp.c_max) == (24.0, 8.0, 0.0, 1.0)
    assert sp.section_modulus == 8.0 and sp.stiffness_ratio == 1.0
    for g in (None, {}, {"w": 0, "d": 1}, {"w": 2, "d": 0}):
        assert section_properties(12.0, 2.0, g).I == 8.0


def test_groove_against_hand_calculation():
    # 12 x 2.5 section, 2.2 wide x 1.0 deep groove.  Hand calc as slab + two ribs (not the "minus a rectangle"
    # formula the module uses): slab 12 x 1.5 at y = -0.5, ribs (12 - 2.2) x 1.0 at y = +0.75.
    sp = section_properties(12.0, 2.5, {"w": 2.2, "d": 1.0})
    a_slab, a_rib = 18.0, 9.8
    yc = (a_slab * -0.5 + a_rib * 0.75) / (a_slab + a_rib)
    inertia = 12 * 1.5 ** 3 / 12 + a_slab * (-0.5 - yc) ** 2 + 9.8 * 1.0 ** 3 / 12 + a_rib * (0.75 - yc) ** 2
    assert sp.area == pytest.approx(27.8)
    assert sp.y_c == pytest.approx(yc) and yc == pytest.approx(-0.059353, abs=1e-6)
    assert sp.I == pytest.approx(inertia) and inertia == pytest.approx(14.10623, abs=1e-4)
    assert sp.I_gross == pytest.approx(15.625)
    assert sp.c_groove == pytest.approx(1.25 - yc) and sp.c_plain == pytest.approx(1.25 + yc)
    assert sp.c_max == sp.c_groove                      # the centroid moves away from the groove
    assert sp.stiffness_ratio == pytest.approx(inertia / 15.625)
    assert set(sp.as_dict()) == {"area", "y_c", "I", "c_groove", "c_plain", "c_max", "I_gross"}


def test_groove_through_the_full_width_limit():
    # a groove almost as wide as the section leaves (nearly) a thinner rectangle
    sp = section_properties(12.0, 3.0, {"w": 12.0 - 1e-9, "d": 1.0})
    assert sp.I == pytest.approx(12.0 * 2.0 ** 3 / 12, rel=1e-6)
    assert sp.y_c == pytest.approx(-0.5, rel=1e-6)


def test_arrays_and_errors():
    t = np.array([1.6, 2.5, 7.0])
    sp = section_properties(12.0, t, {"w": 2.2, "d": 1.0})
    assert sp.I.shape == (3,)
    for i, ti in enumerate(t):
        assert sp.I[i] == pytest.approx(section_properties(12.0, float(ti), {"w": 2.2, "d": 1.0}).I)
    assert np.all(np.diff(sp.stiffness_ratio) > 0)      # the groove matters less on a thick arm
    for b, tt, g in ((12, 2, {"w": 12, "d": 1}), (12, 2, {"w": 2, "d": 2}), (0, 2, None), (12, -1, None)):
        with pytest.raises(ValueError):
            section_properties(b, tt, g)
