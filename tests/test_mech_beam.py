"""Benchmarks for the planar large-deflection beam solver (pusher/mech/beam.py)."""
import time

import numpy as np
import pytest

from pusher.mech.beam import ArmModel, cantilever_tip_deflection, clear_cache

E, B, T, L = 2000.0, 12.0, 2.0, 80.0
I = B * T ** 3 / 12.0


def straight(n_el=80, length=L):
    xs = np.linspace(0.0, length, n_el + 1)
    return np.column_stack([xs, np.zeros_like(xs)])


def strain_energy(m, r, i):
    """Elastic energy of stored step i from the element forces (independent of r.force)."""
    ea = m.E * np.broadcast_to(m.section.area, (m.ne,))
    ei = m.E * np.broadcast_to(m.section.I, (m.ne,))
    n, m1, m2 = r.axial_force[i], r.moment[i, :, 0], r.moment[i, :, 1]
    return float(np.sum(n ** 2 * m.L0 / (2 * ea) + m.L0 * (m1 ** 2 - m1 * m2 + m2 ** 2) / (6 * ei)))


# ---------------------------------------------------------------- straight cantilever
def test_cantilever_small_deflection_stiffness():
    m = ArmModel(straight(), T, B, E, clamped=[0], load_node=80, load_dir=(0, 1))
    r = m.solve(0.4, 4)
    k = 3 * E * I / L ** 3
    assert r.converged
    assert r.k0 == pytest.approx(k, rel=1e-6)
    assert m.linear_stiffness() == pytest.approx(k, rel=1e-6)
    assert r.force_at(0.4) == pytest.approx(k * 0.4, rel=1e-3)
    assert r.force_at(0.0) == 0.0
    assert r.tip_rotation_at(0.4) == pytest.approx(1.5 * 0.4 / L, rel=1e-3)      # +y push -> counter-clockwise
    assert ArmModel(straight(20), T, B, E, load_dir=(0, 1)).solve(0.4, 4).k0 == pytest.approx(k, rel=1e-6)


def test_force_scales_with_modulus_and_shape_does_not():
    a = ArmModel(straight(), T, B, 2000.0, load_dir=(0, 1)).solve(30, 20)
    c = ArmModel(straight(), T, B, 30.0, load_dir=(0, 1)).solve(30, 20)
    assert np.allclose(c.force, a.force * 30.0 / 2000.0, rtol=1e-12)
    assert np.allclose(c.shape_at(30), a.shape_at(30))
    assert c.max_strain_at(30) == pytest.approx(a.max_strain_at(30))


def test_rotated_problem_gives_same_answer():
    r0 = ArmModel(straight(), T, B, E, load_dir=(0, 1)).solve(20, 10)
    th = 0.7
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    r1 = ArmModel(straight() @ rot.T + [5.0, -3.0], T, B, E, load_dir=rot @ [0, 2.5]).solve(20, 10)
    assert np.allclose(r1.force, r0.force, rtol=1e-6)
    assert r1.tip_rotation_at(20) == pytest.approx(r0.tip_rotation_at(20), rel=1e-6)


def test_timoshenko_shear_adds_compliance():
    g = E / 2.6
    m = ArmModel(straight(), T, B, E, G=g, load_dir=(0, 1))
    assert 1 / m.linear_stiffness() == pytest.approx(L ** 3 / (3 * E * I) + L / (5 / 6 * g * B * T), rel=1e-6)


# ---------------------------------------------------------------- elastica (Mattiasson 1981)
ELASTICA = [(1.0, 0.30172, 0.05643), (2.0, 0.49346, 0.16064), (5.0, 0.71379, 0.38763), (10.0, 0.81061, 0.55500)]


@pytest.mark.parametrize("alpha,dv,dh", ELASTICA)
def test_elastica_load_control(alpha, dv, dh):
    down, back, ok = cantilever_tip_deflection(L, T, B, E, alpha * E * I / L ** 2, n_el=80)
    assert ok
    assert down / L == pytest.approx(dv, abs=1.5e-3)       # 0.302, 0.493, 0.714, 0.811
    assert back / L == pytest.approx(dh, abs=1.5e-3)


@pytest.mark.parametrize("alpha,dv,dh", ELASTICA)
def test_elastica_displacement_control(alpha, dv, dh):
    m = ArmModel(straight(), T, B, E, clamped=[0], load_node=80, load_dir=(0, -1))
    r = m.solve(dv * L, 40, use_cache=False)
    assert r.converged and r.unstable_from is None
    assert r.force[-1] * L ** 2 / (E * I) == pytest.approx(alpha, rel=0.01)
    assert -r.slide_at(dv * L) / L == pytest.approx(dh, abs=1.5e-3)     # tip pulled back toward the clamp
    assert np.all(np.diff(r.force) > 0)
    # work done by the contact force equals the stored elastic energy
    work = np.trapezoid(r.force, r.delta)
    assert strain_energy(m, r, -1) == pytest.approx(work, rel=5e-3)


# ---------------------------------------------------------------- fixed-fixed straight beam
def test_fixed_fixed_centre_load():
    m = ArmModel(straight(), T, B, E, clamped=[0, 80], load_node=40, load_dir=(0, 1))
    r = m.solve(6.0, 30)
    k = 192 * E * I / L ** 3
    assert r.converged and r.unstable_from is None
    assert r.k0 == pytest.approx(k, rel=1e-6)
    sec = r.force[1:] / r.delta[1:]
    assert np.all(np.diff(sec) > 0)                         # membrane stiffening
    # one-mode Ritz estimate F = k d (1 + 0.75 (d/t)^2) is an upper bound that is close at d = t
    at_t = r.force_at(T) / (k * T)
    assert 1.5 < at_t < 1.76
    assert 4.0 < r.force_at(6.0) / (k * 6.0) < 1 + 0.75 * 9
    assert np.all(r.axial_force[-1] > 0)                    # the whole beam is in tension
    assert abs(r.tip_rotation_at(6.0)) < 1e-9 and abs(r.slide_at(6.0)) < 1e-9
    assert strain_energy(m, r, -1) == pytest.approx(np.trapezoid(r.force, r.delta), rel=5e-3)


# ---------------------------------------------------------------- quarter-circle cantilever (Castigliano)
@pytest.mark.parametrize("load_dir,cb,ca", [((0, 1), 3 * np.pi / 4 - 2, np.pi / 4), ((1, 0), np.pi / 4, np.pi / 4)])
def test_quarter_circle_cantilever(load_dir, cb, ca):
    rad = 40.0
    phi = np.linspace(np.pi / 2, 0.0, 121)                  # clamp at (0, R), free end at (R, 0)
    nodes = rad * np.column_stack([np.cos(phi), np.sin(phi)])
    m = ArmModel(nodes, T, B, E, clamped=[0], load_node=120, load_dir=load_dir)
    comp = cb * rad ** 3 / (E * I) + ca * rad / (E * B * T)     # bending + axial
    assert 1 / m.linear_stiffness() == pytest.approx(comp, rel=2e-3)
    assert 1 / m.solve(0.2, 2).k0 == pytest.approx(comp, rel=2e-3)


# ---------------------------------------------------------------- bows
def arch(h, n_el=80):
    x = np.linspace(-L / 2, L / 2, n_el + 1)
    return np.column_stack([x, h * 0.5 * (1 + np.cos(2 * np.pi * x / L))])      # zero slope at both clamps


def s_bow(h, n_el=120, half=50.0):
    """Like the real bows: each half dips below the feet and comes back up to the centre (an S per half)."""
    x = np.linspace(-half, half, n_el + 1)
    return np.column_stack([x, -h * np.sin(np.pi * x / half) ** 2])


@pytest.mark.parametrize("nodes", [arch(3.0), arch(8.0), s_bow(6.0)])
def test_bow_pushed_in_stretching_direction(nodes):
    n = len(nodes)
    m = ArmModel(nodes, T, B, E, clamped=[0, n - 1], load_node=n // 2, load_dir=(0, 1))
    r = m.solve(12.0, 40, use_cache=False)
    assert r.converged and r.message == "" and r.unstable_from is None
    assert np.all(np.diff(r.force) > 0)
    assert np.all(np.diff(r.force[1:] / r.delta[1:]) > -1e-9) or r.stiffness_at(12.0) > r.k0   # stiffens
    assert abs(r.tip_rotation_at(12.0)) < 1e-8 and abs(r.slide_at(12.0)) < 1e-8
    u = r.shape_at(12.0) - nodes                            # mirror symmetry about the centre
    assert np.allclose(u[:, 0], -u[::-1, 0], atol=1e-8)
    assert np.allclose(u[:, 1], u[::-1, 1], atol=1e-8)
    assert u[n // 2, 1] == pytest.approx(12.0)


def test_s_bow_is_softer_than_straight_fixed_fixed():
    flat = ArmModel(straight(120, 100.0), T, B, E, clamped=[0, 120], load_node=60, load_dir=(0, 1)).solve(8, 20)
    bow = ArmModel(s_bow(6.0), T, B, E, clamped=[0, 120], load_node=60, load_dir=(0, 1)).solve(8, 20)
    assert bow.force_at(8) < 0.5 * flat.force_at(8)         # the slack in the S delays membrane stiffening


def test_arch_pushed_flat_is_flagged_not_hidden():
    """Pushing an arch toward flat (the snap-through direction) must never raise and must be reported."""
    shallow = ArmModel(arch(3.0), T, B, E, clamped=[0, 80], load_node=40, load_dir=(0, -1)).solve(12, 40, use_cache=False)
    assert shallow.converged and not np.all(np.diff(shallow.force) > 0)      # force dips: symmetric snap-through
    deep = ArmModel(arch(8.0), T, B, E, clamped=[0, 80], load_node=40, load_dir=(0, -1)).solve(12, 40, use_cache=False)
    assert deep.unstable_from is not None and deep.unstable_from < 3.0       # sideways buckling long before flat
    assert "Unstable" in deep.message and not deep.stable_at(deep.delta_reached)
    assert deep.delta_reached <= 12.0 and np.all(np.isfinite(deep.force))
    assert deep.force_at(50.0) == deep.force[-1]                             # queries beyond the data clamp
    assert not deep.in_range(50.0)


def test_axial_push_reports_buckling():
    r = ArmModel(straight(), T, B, E, load_dir=(-1, 0)).solve(2.0, 8, use_cache=False)
    assert r.k0 == pytest.approx(E * B * T / L, rel=1e-6)
    assert r.unstable_from is not None                       # Euler load is 6 N, the first step is at 150 N


# ---------------------------------------------------------------- thin neck
def test_thin_neck_softens_and_concentrates_strain():
    n_el = 80
    x_mid = (np.arange(n_el) + 0.5) * L / n_el
    t = np.full(n_el, T)
    neck = (x_mid > 36) & (x_mid < 44)                       # 8 mm neck at 60 % thickness, mid-span
    t[neck] = 0.6 * T
    m = ArmModel(straight(n_el), t, B, E, load_dir=(0, 1))
    r = m.solve(0.2, 2)
    # Castigliano for a stepped cantilever: compliance = sum over segments of (a2^3 - a1^3) / (3 E I_seg)
    s = L - np.linspace(0, L, n_el + 1)                      # distance from the tip
    comp = np.sum((s[:-1] ** 3 - s[1:] ** 3) / (3 * E * B * t ** 3 / 12))
    k_uniform = 3 * E * I / L ** 3
    assert r.k0 == pytest.approx(1 / comp, rel=1e-6)
    assert r.k0 < 0.9 * k_uniform
    prof = r.strain_profile_at(0.2)
    assert neck[int(np.argmax(prof))]
    f = r.force_at(0.2)
    assert prof.max() == pytest.approx(6 * f * (L - 36.0) / (E * B * (0.6 * T) ** 2), rel=2e-3)
    assert prof.max() > 1.5 * prof[0]                        # more than at the clamp
    thick = t.copy()
    thick[neck] = 1.5 * T
    assert ArmModel(straight(n_el), thick, B, E, load_dir=(0, 1)).solve(0.2, 2).k0 > k_uniform
    # per-node thickness is averaged onto the elements
    assert ArmModel(straight(n_el), np.full(n_el + 1, T), B, E, load_dir=(0, 1)).solve(0.2, 2).k0 == pytest.approx(k_uniform)


# ---------------------------------------------------------------- strain
def test_strain_profile_matches_mc_over_ei():
    m = ArmModel(straight(), T, B, E, load_dir=(0, 1))
    r = m.solve(40.0, 40)
    for d in (1.0, 10.0, 40.0):                              # stored steps (1 mm apart)
        f = r.force_at(d)
        tip_x = r.shape_at(d)[-1, 0]                         # force acts along y, lever arm = deformed x distance
        prof = r.strain_profile_at(d)
        # documented definition: bending M c / (E I) at the element end nearer the clamp + |membrane strain|
        expect = f * (tip_x - r.shape_at(d)[:-1, 0]) * (T / 2) / (E * I) + np.abs(r.axial_strain[int(round(d))])
        assert prof[0] == pytest.approx(f * tip_x * (T / 2) / (E * I), rel=2e-3)
        assert np.allclose(prof, expect, rtol=2e-3, atol=2e-6)
        assert r.max_strain_at(d) == pytest.approx(prof.max()) and int(np.argmax(prof)) == 0
    assert r.max_strain_at(0.5) == pytest.approx(1.5 * T * 0.5 / L ** 2, rel=2e-3)     # 3 t d / (2 L^2)


def test_groove_reduces_stiffness_and_raises_strain():
    from pusher.mech.section import section_properties
    g = {"w": 2.2, "d": 1.0}
    sp = section_properties(B, 2.5, g)
    plain = ArmModel(straight(), 2.5, B, E, load_dir=(0, 1)).solve(0.4, 4)
    cut = ArmModel(straight(), 2.5, B, E, groove=g, load_dir=(0, 1)).solve(0.4, 4)
    assert cut.k0 == pytest.approx(3 * E * sp.I / L ** 3, rel=1e-6)
    assert cut.k0 < plain.k0
    assert cut.max_strain_at(0.4) == pytest.approx(cut.force_at(0.4) * L * sp.c_max / (E * sp.I), rel=2e-3)
    assert cut.max_strain_at(0.4) > plain.max_strain_at(0.4)       # same deflection, extreme fibre further out


# ---------------------------------------------------------------- input handling / contract
def test_contract_and_bad_input():
    m = ArmModel(straight(), T, B, E, clamped=[0], load_node=-1, load_dir=(0, 3))
    r = m.solve(10.0, 5)
    assert r.delta.shape == r.force.shape == (6,)
    assert r.shape_at(10.0).shape == (81, 2) and r.strain_profile_at(10.0).shape == (80,)
    assert r.shape_at(10.0)[-1, 1] == pytest.approx(10.0)
    assert isinstance(r.force_at(3.0), float) and r.force_at(np.array([1.0, 2.0])).shape == (2,)
    assert r.deflection_for_force(r.force_at(7.3)) == pytest.approx(7.3, abs=1e-9)
    assert m.solve(0.0, 5).force.tolist() == [0.0]
    for bad in (dict(nodes=[[0, 0]]), dict(nodes=[[0, 0], [0, 0], [1, 0]]), dict(t=0.0), dict(E=-1.0),
                dict(clamped=[]), dict(load_node=0), dict(load_dir=(0, 0)), dict(groove={"w": 2, "d": 5})):
        kw = dict(nodes=straight(4), t=T, b=B, E=E)
        kw.update(bad)
        with pytest.raises(ValueError):
            ArmModel(**kw)


# ---------------------------------------------------------------- timing
def test_timing_150_elements_40_steps():
    x = np.linspace(0.0, 100.0, 151)
    nodes = np.column_stack([x, 6.0 * np.sin(x / 100.0 * np.pi) ** 2])     # curved cantilever, 150 elements
    m = ArmModel(nodes, 2.5, B, E, clamped=[0], load_node=150, load_dir=(0, 1))
    bow = ArmModel(s_bow(6.0, 150), 2.5, B, 30.0, clamped=[0, 150], load_node=75, load_dir=(0, 1))
    clear_cache()
    t0 = time.perf_counter()
    r = m.solve(25.0, 40, use_cache=False)
    t_cant = time.perf_counter() - t0
    t0 = time.perf_counter()
    rb = bow.solve(16.0, 40, use_cache=False)
    t_bow = time.perf_counter() - t0
    print(f"\n150 elements x 40 steps, uncached: cantilever {t_cant * 1e3:.0f} ms, bow {t_bow * 1e3:.0f} ms")
    assert r.converged and rb.converged
    assert t_cant < 0.5 and t_bow < 0.5
    m.solve(25.0, 40)                                        # cached from here on; a new modulus is free
    assert ArmModel(nodes, 2.5, B, 30.0, load_dir=(0, 1)).solve(25.0, 40).force[-1] == pytest.approx(r.force[-1] * 30 / E)
