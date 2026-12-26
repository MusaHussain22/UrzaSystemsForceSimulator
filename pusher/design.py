"""build_design(config) -> everything the app needs: parts (PartSpecs), per-electrode forces, viewer data, warnings."""
from __future__ import annotations
import hashlib, json, math
import numpy as np
from shapely.geometry import Point
from . import config as C
from .helmet import Helmet, _unit
from .layout import HubGeom, hub_outline
from .arms import ArmDesign
from .parts import cup_spec, cup_dims, puck_spec, coupon_spec, hub_spec

BLADE_TOP_EXTRA = 3.6          # blade top above the pin centre at click 0, minus the click range


def _placement(origin, x, y, z):
    return dict(origin=np.round(origin, 4).tolist(), x=np.round(x, 6).tolist(), y=np.round(y, 6).tolist(), z=np.round(z, 6).tolist())


class Designer:
    def __init__(self, data_dir: str | None = None):
        self.h = Helmet(data_dir) if data_dir else Helmet()
        self._hub = {}
        self._arm_cache = {}
        self._dmin = {}
        from .mech import materials as M           # noqa: late import so the package imports without mech present
        from .mech.beam import ArmModel
        self.M, self.ArmModel = M, ArmModel

    # ---- materials -------------------------------------------------------
    def filament(self, cfg, key):
        for f in cfg.get("custom_filaments", []):
            if f.get("key") == key:
                return self.M.filament_from_dict(f)
        f = self.M.get(key)
        if f is None:
            f = self.M.get("petg")
        return f

    def modulus(self, cfg, key):
        f = self.filament(cfg, key)
        cal = float(cfg.get("calibration", {}).get(key, 1.0))
        return self.M.effective_modulus(f, lines=cfg["global"]["lines"], calibration=cal), f

    # ---- hub -------------------------------------------------------------
    def hub_geom(self, g):
        key = (g["hub_center_y"], g["hub_half_w"], g["glue_gap"], g["hub_t"])
        if key not in self._hub:
            self._hub = {key: HubGeom(self.h, g)}
        hub = self._hub[key]
        hub.g = g
        return hub

    # ---- depth -----------------------------------------------------------
    def gap_min(self, g, site):
        """Smallest scalp gap at which the device fits: when worn the cup sits where the scalp puts it, and its
        blades (click range + fixed height) must still clear the shell.  Measured on the real shell surface
        around the electrode axis, because the roof is curved and the blade corners sit closer to it than the axis."""
        key = (site["name"], g["click_range"], g["shell_clear"], g["floor_t"], g["eye_h"], g["blade_w"], g["blade_t"], g["arm_w"])
        if key in self._dmin:
            return self._dmin[key]
        a = site["axis"]
        pin_min = g["eye_h"] / 2 + 0.5
        stack = pin_min + g["click_range"] + BLADE_TOP_EXTRA + g["floor_t"]     # cartridge back -> blade top
        h_ = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = _unit(np.cross(a, h_))
        e2 = np.cross(a, e1)
        rad = math.hypot(g["blade_w"] / 2, g["arm_w"] / 2 + g["blade_t"] + 0.7)
        ring = [rad * (math.cos(t_) * e1 + math.sin(t_) * e2) for t_ in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        gap = stack + g["shell_clear"] - site["shell_gap"]
        for _ in range(3):
            top = site["back"] + a * (gap - stack)
            clr = float(self.h.distance("shell_inner", np.array([top + r_ for r_ in ring])).min())
            gap += (g["shell_clear"] - clr) * 1.05
        self._dmin[key] = gap
        return gap

    def depth_base(self, g, sc, site):
        """Design depth: by default the scalp gap plus the deflection we want at click 0."""
        if sc["depth_base"] is None:
            return max(0.0, sc["gap"] + sc["design_defl"])
        return float(sc["depth_base"])

    # ---- one arm (cached) --------------------------------------------------
    def _solve_arm(self, cfg, hub, hub_poly, name, sc, site, D_base, seat_xy):
        g = cfg["global"]
        E, fil = self.modulus(cfg, sc["filament"])
        gkeys = ("arm_w", "foot_len", "foot_t", "neck_len", "neck_ratio", "eye_len", "eye_h", "click_range", "floor_t", "hub_t",
                 "glue_gap", "seat_depth", "hub_center_y", "hub_half_w", "hub_window_half_w", "bow_foot_x", "bow_inner_r", "groove_w", "groove_d",
                 "post_h", "post_pitch", "pretilt", "pin_tap_d", "screw_clear_d", "ridge_h", "ridge_w")
        key = hashlib.md5(json.dumps([name, round(D_base, 3), sc["t"], sc["arm"], round(E, 3), round(sc["gap"], 3),
                                      None if seat_xy is None else [round(v, 3) for v in seat_xy], [g[k] for k in gkeys]]).encode()).hexdigest()
        if key in self._arm_cache:
            return self._arm_cache[key]
        dmax = 16.0 if sc["arm"] == "bow" else 26.0

        def run(pretilt):
            arm = ArmDesign(self.h, hub, g, name, sc, site, D_base, pretilt=pretilt, hub_poly=hub_poly, seat_xy=seat_xy)
            bi = arm.beam_input()
            m = self.ArmModel(bi["nodes"], bi["t"], bi["b"], E, clamped=bi["clamped"],
                              load_node=bi["load_node"], load_dir=(0.0, 1.0))
            return arm, bi, m.solve(delta_max=dmax, steps=40)
        arm, bi, res = run(0.0)
        if g["pretilt"] and sc["arm"] == "cantilever":
            d0 = max(0.0, D_base - sc["gap"])
            psi = float(res.tip_rotation_at(min(d0, dmax)))
            if abs(psi) > math.radians(0.5):
                arm, bi, res = run(float(np.clip(-psi, -0.4, 0.4)))
        out = dict(arm=arm, beam=bi, res=res, E=E, filament=fil, dmax=dmax)
        if len(self._arm_cache) > 400:
            self._arm_cache.clear()
        self._arm_cache[key] = out
        return out

    # ---- seat positions (hub-local plan) -----------------------------------
    def _seat_xy(self, hub, g, name, E, a, y_front, y_rear, y_side=None):
        el, al = hub.to_local(E), hub.vec_local(a)
        Xo, Xi = g["hub_half_w"], g["hub_window_half_w"]
        if name == "Fz":
            return [0.0, y_front]
        if name in ("O1", "O2"):
            s = (y_rear - el[1]) / al[1] if abs(al[1]) > 1e-6 else 0.0
            x = el[0] + s * al[0]
            sgn = -1.0 if name == "O1" else 1.0
            x = sgn * float(np.clip(abs(x), Xi + 8.0, Xo - 8.0))
            return [x, y_rear]
        sgn = 1.0 if name == "GND" else -1.0
        x = sgn * g["bow_foot_x"]
        if y_side is not None:              # midway between the Cz and REF bow feet on the same rail
            return [x, y_side]
        s = (x - el[0]) / al[0] if abs(al[0]) > 1e-6 else 0.0
        return [x, el[1] + s * al[1]]

    # ---- main --------------------------------------------------------------
    def _ctx(self, cfg):
        g = cfg["global"]
        h = self.h
        hub = self.hub_geom(g)
        sites = {n: h.site(n) for n in C.SITE_ORDER}
        dm = cup_dims(g, h.cartridge["d_back"])
        pin_min = dm["pin_min"]
        Db = {n: self.depth_base(g, cfg["sites"][n], sites[n]) for n in C.SITE_ORDER}
        eye = {n: sites[n]["back"] + sites[n]["axis"] * (Db[n] - g["floor_t"] - pin_min) for n in C.SITE_ORDER}
        y_cz = hub.to_local(eye["Cz"])[1]
        y_pz = hub.to_local(eye["Pz"])[1]
        outline, y_front, y_rear = hub_outline(hub, g, y_cz, y_pz, dm["Ro"])
        y_side = 0.5 * (y_cz + hub.to_local(eye["REF"])[1])
        return dict(g=g, hub=hub, sites=sites, dm=dm, pin_min=pin_min, Db=Db, eye=eye, outline=outline,
                    y_front=y_front, y_rear=y_rear, y_side=y_side)

    def _site_solution(self, cfg, ctx, n):
        sc, site, g, hub = cfg["sites"][n], ctx["sites"][n], ctx["g"], ctx["hub"]
        seat_xy = None if sc["arm"] == "bow" else self._seat_xy(hub, g, n, ctx["eye"][n], site["axis"], ctx["y_front"], ctx["y_rear"], ctx["y_side"])
        return self._solve_arm(cfg, hub, ctx["outline"], n, sc, site, ctx["Db"][n], seat_xy)

    def site_force(self, cfg, n, ctx=None):
        """Force (N) at the current setting for one electrode, without building anything else."""
        ctx = ctx or self._ctx(cfg)
        sol = self._site_solution(cfg, ctx, n)
        sc = cfg["sites"][n]
        delta = max(0.0, ctx["Db"][n] + sc["click"] - sc["gap"])
        return float(sol["res"].force_at(min(delta, sol["dmax"]))), sol

    def build(self, cfg: dict | None, with_parts: bool = True) -> dict:
        cfg = C.normalize(cfg)
        ctx = self._ctx(cfg)
        g, h, hub, sites, dm, pin_min, Db, eye, outline = (ctx["g"], self.h, ctx["hub"], ctx["sites"], ctx["dm"], ctx["pin_min"],
                                                            ctx["Db"], ctx["eye"], ctx["outline"])
        warnings = []
        out_sites, parts, seats, view = {}, [], [], {}
        t_list = []
        for n in C.SITE_ORDER:
            sc, site = cfg["sites"][n], sites[n]
            if not sc["enabled"]:
                continue
            try:
                sol = self._site_solution(cfg, ctx, n)
            except Exception as e:                                   # geometry failed for this site: report, keep going
                warnings.append(dict(site=n, level="error", msg=f"could not build the arm: {e}"))
                continue
            arm, res, fil = sol["arm"], sol["res"], sol["filament"]
            t_list.append(sc["t"])
            D = Db[n] + sc["click"]
            delta = max(0.0, D - sc["gap"])
            dcl = min(delta, sol["dmax"])
            F = float(res.force_at(dcl))
            strain = float(res.max_strain_at(dcl))
            lim = float(getattr(fil, "max_strain_design", 0.02) or 0.02)
            # hard stop: last click that keeps the force under f_max
            slot = 0
            for c in range(0, g["click_range"] + 1):
                dd = max(0.0, Db[n] + c - sc["gap"])
                if dd <= sol["dmax"] and float(res.force_at(dd)) <= g["f_max"] + 1e-9:
                    slot = c
                else:
                    break
            gmin = self.gap_min(g, site)
            dmin = max(0.0, sc["gap"])
            if sc["gap"] < gmin - 0.05:
                warnings.append(dict(site=n, level="warn", msg=f"scalp gap {sc['gap']:.1f} mm is less than the {gmin:.1f} mm this cup needs between the "
                                     f"electrode and the shell; lower the click range or the cup will touch the shell"))
            if D < sc["gap"]:
                warnings.append(dict(site=n, level="info", msg="electrode does not reach the scalp at this depth (no contact)"))
            if F > g["f_max"]:
                warnings.append(dict(site=n, level="warn", msg=f"force {F:.2f} N is above the {g['f_max']:.1f} N limit"))
            if strain > lim:
                warnings.append(dict(site=n, level="warn", msg=f"arm strain {strain * 100:.1f}% exceeds the {lim * 100:.1f}% working limit for {fil.name}"))
            if delta > sol["dmax"]:
                warnings.append(dict(site=n, level="warn", msg=f"deflection {delta:.1f} mm is beyond the solved range ({sol['dmax']:.0f} mm)"))
            if not res.in_range(delta):
                warnings.append(dict(site=n, level="warn", msg=f"the beam solve only reached {res.delta_reached:.1f} mm of deflection"
                                     f"{' (' + res.message + ')' if res.message else ''}; the force shown is not reliable"))
            elif not res.converged:
                warnings.append(dict(site=n, level="info", msg=f"beam solver stopped at {res.delta_reached:.1f} mm ({res.message}); values below that are fine"))
            uf = res.unstable_from
            if uf is not None and delta >= uf - 1e-9:
                warnings.append(dict(site=n, level="warn", msg=f"the arm can snap to another shape from {uf:.1f} mm of deflection; "
                                     f"the force shown is an upper bound. Use less deflection or a larger bow fold radius"))
            if sc["click"] > slot:
                warnings.append(dict(site=n, level="warn", msg=f"click {sc['click']} is past the hard stop at {slot}"))
            # clearances (free and worn)
            chk = self._clearances(hub, outline, arm, sol, dcl)
            for m_ in chk["msgs"]:
                warnings.append(dict(site=n, level="warn", msg=m_))
            # frames
            xf, yf, zf = arm.cup_axes()
            o_free = arm.E + zf * (g["floor_t"] + pin_min + sc["click"])
            psi = float(res.tip_rotation_at(dcl)) if delta > 0 else 0.0
            shape = np.asarray(res.shape_at(dcl))
            eye_w = arm.c2w(shape[sol["beam"]["load_node"]])
            xw, yw, zw = arm.cup_axes(extra_rot=psi)
            o_worn = eye_w + zw * (g["floor_t"] + pin_min + sc["click"])
            rs = arm.ridge_side()
            cup_pl = _placement(o_free, xf, yf, zf)
            if with_parts:
                parts.append(arm.partspec())
                parts.append(cup_spec(g, f"Cup_{n}", slot, rs, cup_pl, h.cartridge["d_back"]))
                if site["dummy"]:
                    parts.append(puck_spec(f"Puck_{n}", cup_pl, h.cartridge["d_back"]))
            for k, s_ in enumerate(arm.seats):
                seats.append(dict(name=f"Arm_{n}" + (f"_{k + 1}" if len(arm.seats) > 1 else ""), origin=s_["origin"], u=s_["u"], n=s_["n"]))
            curve_d = np.linspace(0, sol["dmax"], 41)
            out_sites[n] = dict(
                name=n, cyton=site["cyton"], dummy=bool(site["dummy"]), arm=sc["arm"], filament=fil.key, filament_name=fil.name,
                E=round(sol["E"], 1), t=sc["t"], free_length=round(arm.free_length, 1),
                depth_base=round(Db[n], 2), depth_min=round(dmin, 2), gap_min=round(gmin, 2), depth_auto=sc["depth_base"] is None, click=sc["click"],
                depth=round(D, 2), gap=sc["gap"], deflection=round(delta, 2), force=round(F, 3), k0=round(float(res.k0), 4),
                strain=round(strain, 5), strain_limit=lim, hard_stop_click=slot,
                pressure_kpa=round(F / (math.pi * (h.cartridge["gel_d"] / 2) ** 2) * 1000.0, 2),
                tip_tilt_deg=round(math.degrees(arm.pretilt + psi), 2), pretilt_deg=round(math.degrees(arm.pretilt), 2),
                curve=dict(delta=np.round(curve_d, 3).tolist(), force=[round(float(res.force_at(d)), 4) for d in curve_d]),
                shell_clear_free=round(chk["shell_free"], 2), shell_clear_worn=round(chk["shell_worn"], 2),
                hub_clear=round(chk["hub"], 2), blade_clear_worn=round(chk["blade"], 2),
            )
            nb = sol["beam"]["nodes"]
            view[n] = dict(
                free=arm.c2w(nb).round(3).tolist(), worn=arm.c2w(shape).round(3).tolist(),
                thickness=np.round(np.r_[sol["beam"]["t"], sol["beam"]["t"][-1]], 3).tolist(), width=g["arm_w"],
                normal=arm.w.round(5).tolist(),
                cup_free=cup_pl, cup_worn=_placement(o_worn, xw, yw, zw),
                electrode_free=_placement(o_free - zf * 1.63, xf, yf, zf), electrode_worn=_placement(o_worn - zw * 1.63, xw, yw, zw),
                strain=np.round(np.asarray(res.strain_profile_at(dcl)), 5).tolist(),
            )
        # seats must sit on the hub
        for s_ in seats:
            l = hub.to_local(s_["origin"])
            if not outline.buffer(-3.0).contains(Point(l[0], l[1])):
                warnings.append(dict(site=s_["name"], level="warn", msg="arm foot is at or beyond the hub edge"))
        self._arm_arm(view, g, warnings)
        if with_parts:
            parts.insert(0, hub_spec(hub, g, outline, seats))
            t_c = max(set(t_list), key=t_list.count) if t_list else 2.5
            parts.append(coupon_spec(g, t_c))
        # the CAD head is bigger than the wearer's (that is why the electrodes do not reach): for display, scale it
        # about the helmet centre so its surface passes through the scalp points implied by the gaps
        ratios = []
        for n in out_sites:
            tip = sites[n]["tip"] + sites[n]["axis"] * cfg["sites"][n]["gap"]
            v = tip - h.center
            ratios.append(float(np.linalg.norm(v) / h.radius("head", v)[0]))
        head_scale = float(np.median(ratios)) if ratios else 1.0
        hub_l = np.array(outline.exterior.coords)
        hub_ring = [hub.under_point_world(x, y).round(2).tolist() for x, y in hub_l]
        return dict(config=cfg, sites=out_sites, view=view, parts=parts, warnings=warnings,
                    hub=dict(outline_world=hub_ring, thickness=g["hub_t"], normal=hub.z.round(5).tolist()),
                    head=dict(scale=round(head_scale, 4), center=h.center.round(3).tolist()),
                    totals=dict(n=len(out_sites), force_sum=round(sum(s["force"] for s in out_sites.values()), 2)))

    # ---- checks ------------------------------------------------------------
    def _clearances(self, hub, outline, arm, sol, delta):
        g, h = self.g_of(arm), self.h
        res, bi = sol["res"], sol["beam"]
        nb = bi["n_band"]
        t_el = np.r_[bi["t"], bi["t"][-1]]
        msgs = []

        def shell_min(nodes_c):
            P = arm.c2w(nodes_c)
            idx = np.arange(0, len(P), 3)
            d = h.distance("shell_inner", P[idx]) - t_el[idx] / 2
            return float(d.min())
        free_c, worn_c = bi["nodes"], np.asarray(res.shape_at(delta))
        sf, sw = shell_min(free_c[:nb]), shell_min(worn_c[:nb])
        need = g["post_h"] + 0.3
        if sw < need:
            msgs.append(f"arm comes within {sw:.1f} mm of the shell when worn (wire posts need {need:.1f} mm)")
        # hub underside clearance for band nodes that are under the hub but outside the seat pockets
        hubc = 99.0
        for nodes_c in (free_c, worn_c):
            P = arm.c2w(nodes_c)
            for i in range(0, len(P), 2):
                l = hub.to_local(P[i])
                if not outline.contains(Point(l[0], l[1])):
                    continue
                if any(np.linalg.norm(P[i] - s_["origin"]) < g["foot_len"] / 2 + 10.0 for s_ in arm.seats):
                    continue
                hubc = min(hubc, hub.under_z(l[0], l[1]) - l[2] - t_el[i] / 2)
        if hubc < 0.3:
            msgs.append(f"arm touches the hub underside (clearance {hubc:.1f} mm)")
        # blade top vs shell, worn
        x, y, z = arm.cup_axes(extra_rot=float(res.tip_rotation_at(delta)) if delta > 0 else 0.0)
        eye_w = arm.c2w(worn_c[bi["load_node"]])
        top = eye_w - z * (g["click_range"] + BLADE_TOP_EXTRA)
        corners = [top + x * sx * g["blade_w"] / 2 + y * sy * (g["arm_w"] / 2 + g["blade_t"] + 0.7) for sx in (-1, 1) for sy in (-1, 1)]
        blade = float(h.distance("shell_inner", np.array(corners)).min())
        if blade < 0.3:
            msgs.append(f"cup blades touch the shell when worn (clearance {blade:.1f} mm)")
        return dict(shell_free=sf, shell_worn=sw, hub=hubc, blade=blade, msgs=msgs)

    @staticmethod
    def g_of(arm):
        return arm.g

    @staticmethod
    def _arm_arm(view, g, warnings):
        names = list(view)
        W = g["arm_w"]
        for i in range(len(names)):
            A = np.asarray(view[names[i]]["free"])[::3]
            for j in range(i + 1, len(names)):
                B = np.asarray(view[names[j]]["free"])[::3]
                d = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2).min()
                if d < W * 0.75:
                    warnings.append(dict(site=f"{names[i]}/{names[j]}", level="warn", msg=f"arms pass within {d:.1f} mm of each other"))

    # ---- auto-size ----------------------------------------------------------
    def autosize(self, cfg: dict | None, t_min: float = 1.6, t_max: float = 7.0, switch_material: bool = True) -> dict:
        """Pick each arm's thickness so the force at the current setting hits f_target.
        If the target cannot be reached between t_min and t_max with the arm's filament and switch_material is on,
        try TPU 95A (when too stiff) or PETG (when too soft).  Returns the updated config; cfg["autosize_notes"] says what changed."""
        cfg = C.normalize(cfg)
        g = cfg["global"]
        ctx = self._ctx(cfg)
        notes = []
        for n in C.SITE_ORDER:
            sc = cfg["sites"][n]
            if not sc["enabled"]:
                continue

            def force(t):
                sc["t"] = round(float(t), 2)
                try:
                    return self.site_force(cfg, n, ctx)[0]
                except Exception:
                    return None

            def solve_t():
                flo, fhi = force(t_min), force(t_max)
                if flo is None or fhi is None:
                    return None, "fail"
                if flo > g["f_target"] * 1.05:
                    return t_min, "too_stiff"
                if fhi < g["f_target"] * 0.95:
                    return t_max, "too_soft"
                lo, hi = t_min, t_max
                for _ in range(10):
                    mid = 0.5 * (lo + hi)
                    fm = force(mid)
                    if fm is None:
                        return None, "fail"
                    if fm < g["f_target"]:
                        lo = mid
                    else:
                        hi = mid
                return round(0.5 * (lo + hi) * 10) / 10.0, "ok"
            t0, f0 = sc["t"], sc["filament"]
            t_, st = solve_t()
            if st in ("too_stiff", "too_soft") and switch_material:
                alt = "tpu_95a" if st == "too_stiff" else "petg"
                if alt != sc["filament"]:
                    sc["filament"] = alt
                    t2, st2 = solve_t()
                    if st2 == "ok":
                        t_, st = t2, "ok"
                        notes.append(dict(site=n, msg=f"switched to {alt} to reach the target force"))
                    else:
                        sc["filament"] = f0
            if t_ is None:
                sc["t"] = t0
                notes.append(dict(site=n, msg="could not size this arm"))
                continue
            sc["t"] = t_
            if st == "too_stiff":
                notes.append(dict(site=n, msg=f"still above target at the thinnest arm ({t_min} mm): use a softer filament or less deflection"))
            elif st == "too_soft":
                notes.append(dict(site=n, msg=f"still below target at the thickest arm ({t_max} mm): use a stiffer filament or more deflection"))
        cfg["autosize_notes"] = notes
        return cfg


_designer = None


def get_designer() -> Designer:
    global _designer
    if _designer is None:
        _designer = Designer()
    return _designer


def build_design(cfg: dict | None = None, with_parts: bool = True) -> dict:
    return get_designer().build(cfg, with_parts=with_parts)
