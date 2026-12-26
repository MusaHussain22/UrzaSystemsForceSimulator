"""Built-in filament table (exactly five common filaments) and stiffness helpers.

Every number in the table was read from a manufacturer technical data sheet for PRINTED
specimens (100 % infill) unless the entry says otherwise; the sheet is named in ``source``.
"XY" = specimen printed flat, loaded in the layer plane (what an arm printed on its side sees);
"Z" = loaded across the layers.  Data-sheet values are typical values for one brand, printer
and profile: real spools differ by +-10..20 % for the rigid plastics and several-fold for TPU,
so the coupon calibration (``calibrate_from_coupon``) is the only way to get a trustworthy
stiffness for a specific spool.

Why these five: PLA, PETG, ABS/ASA and TPU 95A are the four filaments practically every desktop
printer owner has; nylon is the common "engineering" step up and the only one of the five with
a clearly larger elastic working strain.  PETG and TPU 95A are the two that suit the arms;
PLA is listed because people will try it (rigid parts only).  Not included on purpose: PC
(hard to print, stiffer than needed), PP (ideal hinge material but poor bed adhesion/warping),
fibre-filled grades (stiff and brittle across the lines - wrong for a spring).

``max_strain_design`` - sustained elastic working strain for a spring (NOT strain at break)
--------------------------------------------------------------------------------------------
The arm holds a deflection for hours, so the limit has to be far below yield.  Rule used for
the rigid plastics: half of the elastic strain at the printed tensile strength,

    max_strain_design = 0.5 * strength_xy / E_xy        (rounded to 0.001)

i.e. the extreme fibre sits at about half the printed strength.  For comparison, Bayer's
"Snap-Fit Joints for Plastics - A Design Guide" allows amorphous plastics 70 % of the yield
strain for ONE brief deflection and 60 % of that for frequent ones; a permanently loaded spring
must be more conservative than a snap-fit, hence 50 % of sigma/E.
    PETG   0.5 * 34 / 1810     = 0.0094 -> 0.009
    PLA    0.5 * 39 / 2680     = 0.0073, x 2/3 because PLA creeps and relaxes quickly near its
                                 57 degC HDT / 60 degC Tg (same sheet)        -> 0.005
    ABS    0.5 * 33.4 / 2246.6 = 0.0074 -> 0.007
    PA12   0.5 * 49.3 / 1510   = 0.0163 -> 0.016   (yield strength; yield elongation is 6.1 %)
    TPU    the rule does not apply (no yield, > 500 % at break).  0.10 is an engineering
           judgement, NOT a data-sheet value: it is roughly where the linear modulus stops
           describing TPU (Polymaker: 11.1 MPa at 100 % strain against E = 33.6 MPa, i.e. the
           secant modulus has dropped to a third), so beyond it this linear model over-predicts
           the force.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class Filament:
    key: str
    name: str
    family: str
    E_xy: float                 # MPa, modulus along the print lines
    E_z: float                  # MPa, modulus across layers
    strength_xy: float          # MPa
    strength_z: float           # MPa
    elong_break: float          # %
    density: float              # g/cm3
    max_strain_design: float    # working strain limit used for the warnings
    use: str = ""               # what it is good for in this device
    source: str = ""
    verified: bool = False
    notes: str = ""
    vendor: str = "generic"

    def to_dict(self) -> dict:
        return asdict(self)


_TABLE = [
    Filament("petg", "PETG", "PETG", 1810.0, 1540.0, 34.0, 23.0, 8.6, 1.28, 0.009,
             use="Best all-round choice: springy long arms, hub and cups.",
             source="https://botland.com.pl/img/art/inne/25540_karta_produktu.pdf",
             verified=True, vendor="Bambu Lab PETG HF",
             notes="Bambu PETG HF Technical Data Sheet V1.0 (reseller-hosted copy): Young's modulus 1810+-190 (X-Y) / "
                   "1540+-130 (Z) MPa, tensile strength 34+-4 / 23+-4 MPa, elongation at break 8.6 % (X-Y) / 5.1 % (Z), "
                   "bending modulus 2050+-120 / 1810+-140 MPa, HDT 69 degC at 0.45 MPa. "
                   "Polymaker PolyLite PETG (TDS V5.4) is stiffer and stronger: 2117 / 1899 MPa, 50.8 / 42.8 MPa."),
    Filament("tpu_95a", "TPU 95A", "TPU", 33.6, 28.0, 23.7, 6.4, 551.0, 1.22, 0.10,
             use="Soft arms: short bows and thick, very compliant arms. Not for the hub or cups. "
                 "Calibrate with the coupon before trusting any force.",
             source="https://polymaker.com/wp-content/uploads/lana-downloads/PolyFlex-TPU95_TDS_EN_V5.4.pdf",
             verified=False, vendor="Polymaker PolyFlex TPU95 (median of five sheets)",
             notes="NOT a verified set. E_xy 33.6 MPa and elongation 551 % were read from the Polymaker PolyFlex TPU95 "
                   "sheet (V5.4, ISO 37); that sheet has no Z modulus and no tensile strength. E_z = 0.84 x E_xy is DERIVED "
                   "from the Z/XY ratio on the UltiMaker (56/67) and Bambu (7.8/9.2) sheets; the strengths are the lowest "
                   "read values (UltiMaker TPU 95A v2.01: 23.7 MPa flat, 6.4 MPa upright). "
                   "'95A' TPU Young's modulus differs 7-fold between brands' sheets: Bambu TPU 95A 9.2, Bambu TPU 95A HF 9.8, "
                   "Polymaker 33.6, BASF Ultrafuse 48.4, UltiMaker 67 MPa (33.6 is the median). "
                   "Without a coupon calibration a TPU force can be wrong by a factor of 2-4 either way."),
    Filament("pla", "PLA", "PLA", 2680.0, 2160.0, 39.0, 35.0, 12.2, 1.24, 0.005,
             use="Hub and cups only. Arms creep and lose force over days, and soften in a hot car.",
             source="https://cdn.shopify.com/s/files/1/0380/5149/files/Bambu_PLA_Basic_Technical_Data_Sheet.pdf",
             verified=True, vendor="Bambu Lab PLA Basic",
             notes="Bambu PLA Basic Technical Data Sheet V2.0: Young's modulus 2680+-130 (X-Y) / 2160+-90 (Z) MPa, tensile "
                   "strength 39+-2 / 35+-3 MPa, elongation at break 12.2 % / 7.5 %, bending modulus 2750 / 2370 MPa, "
                   "HDT 57 degC at 0.45 MPa, glass transition 60 degC."),
    Filament("abs", "ABS / ASA", "ABS", 2246.6, 2080.9, 33.4, 29.7, 17.9, 1.12, 0.007,
             use="Rigid parts and stiffer arms where heat resistance matters. Needs an enclosure.",
             source="https://polymaker.com/wp-content/uploads/lana-downloads/PolyLite-ABS_TDS_EN_V5.4.pdf",
             verified=True, vendor="Polymaker PolyLite ABS",
             notes="Polymaker PolyLite ABS TDS V5.4: Young's modulus 2246.6+-58.2 (X-Y) / 2080.9+-92.7 (Z) MPa, tensile "
                   "strength 33.4 / 29.7 MPa, elongation at break 17.9 % (X-Y) but only 3.1 % (Z), bending modulus 2127 MPa, "
                   "HDT 100 degC at 0.45 MPa, density 1.12. ASA is close: Bambu ASA (TDS V3.0) 2450 / 2120 MPa, 37 / 31 MPa, "
                   "9.2 % / 4.6 %, density 1.05. One copy of the Bambu ABS sheet (V2.0) lists 3800 MPa, which contradicts "
                   "its own 1880 MPa bending modulus and was not used."),
    Filament("nylon", "Nylon (PA12)", "PA", 1510.0, 1250.0, 49.3, 41.8, 30.0, 1.01, 0.016,
             use="Toughest arms and flexure necks: about twice the working strain of PETG. Must be printed and kept dry.",
             source="https://prod-cms.stratasys.com/siteassets/materials/materials-catalog/fdm-materials/nylon-12/"
                    "mds_fdm_nylon-12_0921a.pdf",
             verified=True, vendor="Stratasys FDM Nylon 12",
             notes="Stratasys FDM Nylon 12 material data sheet (industrial printer, unfilled PA12, measured as printed): "
                   "tensile modulus 1.51 GPa on edge (XZ) / 1.25 GPa upright (ZX), yield strength 49.3 / 41.8 MPa, elongation "
                   "at yield 6.1 % / 5.8 %, at break 30 % / 6.5 %, flexural modulus 1.26 / 1.20 GPa, specific gravity 1.01. "
                   "No desktop-brand unfilled PA12 sheet was found; hobby nylons are often PA6/66 blends or fibre-filled and "
                   "behave differently, and all nylons soften as they absorb moisture - calibrate."),
]
_BY_KEY = {f.key: f for f in _TABLE}
_ALIASES = {"generic_petg": "petg", "generic_tpu_95a": "tpu_95a", "generic_pla": "pla"}

# Other data-sheet moduli that were read while building the table (MPa, printed specimens), so a UI
# can show how much brands differ.  (vendor / product, E_xy, E_z or None, source URL)
OTHER_SHEETS = {
    "petg": [("Polymaker PolyLite PETG V5.4", 2116.8, 1898.7,
              "https://polymaker.com/wp-content/uploads/lana-downloads/PolyLite_PETG_TDS_EN_V5.4.pdf")],
    "tpu_95a": [("Bambu Lab TPU 95A V3.0", 9.2, 7.8,
                 "https://cdn.shopify.com/s/files/1/0645/5876/0155/files/Bambu_TPU_95A_Technical_Data_Sheet.pdf"),
                ("Bambu Lab TPU 95A HF V1.0", 9.8, 7.4,
                 "https://www.additive-x.com/shop/mpattachments/file/viewonline/id/823/product_id/2584"),
                ("BASF Ultrafuse TPU 95A v1.0", 48.4, 46.7,
                 "https://cdn.shopify.com/s/files/1/0264/8791/4555/files/Ultrafuse_TPU_95A_TDS_EN_v1.0.pdf"),
                ("UltiMaker TPU 95A v2.01", 67.0, 56.0,
                 "https://um-support-files.ultimaker.com/materials/2.85mm/tds/TPU-95A/TDS-TPU95A-V2.01-250915.pdf")],
    "abs": [("Bambu Lab ASA V3.0", 2450.0, 2120.0,
             "https://polyalkemi.no/wp-content/uploads/2024/01/Bambu_ASA_Technical_Data_Sheet.pdf")],
}


def modulus_range(key: str) -> tuple:
    """(lowest, highest) E_xy in MPa over the built-in entry and the other sheets read for ``key``."""
    f = get(key)
    if f is None:
        raise KeyError(key)
    vals = [f.E_xy] + [row[1] for row in OTHER_SHEETS.get(f.key, [])]
    return (min(vals), max(vals))


def get(key: str) -> Optional[Filament]:
    return _BY_KEY.get(_ALIASES.get(key, key))


def all_filaments() -> list:
    return list(_TABLE)


def filament_from_dict(d: dict) -> Filament:
    base = dict(key=d.get("key", "custom"), name=d.get("name", "Custom"), family=d.get("family", "custom"),
                E_xy=float(d.get("E_xy", d.get("E", 2000.0))), E_z=float(d.get("E_z", d.get("E_xy", d.get("E", 2000.0)) * 0.8)),
                strength_xy=float(d.get("strength_xy", 40.0)), strength_z=float(d.get("strength_z", 25.0)),
                elong_break=float(d.get("elong_break", 5.0)), density=float(d.get("density", 1.2)),
                max_strain_design=float(d.get("max_strain_design", 0.012)), use=d.get("use", ""), source=d.get("source", "user"),
                verified=False, notes=d.get("notes", "user-entered"))
    return Filament(**base)


def effective_modulus(f: Filament, lines: str = "along", calibration: float = 1.0) -> float:
    """Bending modulus of an arm for a print-line direction.
    along   : lines run along the arm (arm printed on its side) -> E_xy
    across  : lines run across the arm in the layer plane -> between E_xy and E_z (bead-to-bead bonds carry the bending)
    stacked : layers stacked along the arm length -> E_z
    """
    if lines == "along":
        e = f.E_xy
    elif lines == "stacked":
        e = f.E_z
    else:
        e = 0.5 * (f.E_xy + f.E_z)
    return float(e) * float(calibration)


def effective_strain_limit(f: Filament, lines: str = "along") -> float:
    """Working strain limit for a print-line direction.  The 0.7 / 0.5 factors are a judgement: on the sheets above the
    Z strength is 68-90 % of X-Y but the Z elongation at break is only 20-60 % of it (3.1 % for ABS)."""
    k = {"along": 1.0, "across": 0.7, "stacked": 0.5}.get(lines, 1.0)
    return f.max_strain_design * k


def calibrate_from_coupon(mass_g: float, deflection_mm: float, free_length_mm: float, t: float, b: float) -> dict:
    """Modulus that reproduces the measured tip drop of a straight cantilever coupon under a hanging mass.

    ``deflection_mm`` is the vertical drop of the load point caused by the mass, measured from where the tip rests
    WITHOUT the mass (the strip's own weight then cancels to first order and is ignored here).

    Shapes depend only on load / E, so one displacement-controlled large-deflection solve at unit modulus gives the
    force per unit modulus at the measured drop and E = P / that.  Returns E, the small-deflection estimate
    E_small_deflection = P L^3 / (3 d I), force_N, and two diagnostics: ``sensitivity`` (% error in E per % error in
    the measured drop; 1 for a small drop, growing as the strip hangs down) and ``warning`` ("" or advice).
    Raises ValueError for unusable input (non-positive numbers, drop >= 90 % of the free length).
    """
    import math
    import numpy as np
    from .beam import ArmModel
    vals = dict(mass_g=mass_g, deflection_mm=deflection_mm, free_length_mm=free_length_mm, t=t, b=b)
    for k, v in vals.items():
        if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
            raise ValueError(f"{k} must be a positive number")
    L, d = float(free_length_mm), float(deflection_mm)
    if d >= 0.9 * L:
        raise ValueError("the drop is 90 % of the free length or more: the strip hangs almost straight down and the "
                         "modulus cannot be resolved; use a lighter weight")
    P = mass_g * 9.80665e-3
    I = b * t ** 3 / 12.0
    e_small = P * L ** 3 / (3.0 * d * I)
    n_el = 80
    xs = np.linspace(0.0, L, n_el + 1)
    m = ArmModel(np.column_stack([xs, np.zeros_like(xs)]), t, b, 1.0, clamped=[0], load_node=n_el, load_dir=(0.0, -1.0))
    steps = max(8, int(math.ceil(60.0 * d / L)))
    r = m.solve(delta_max=d, steps=steps, use_cache=False)
    f_unit = float(r.force[-1])
    if not r.converged or not (f_unit > 0.0):
        raise ValueError(f"the coupon solve did not converge ({r.message or 'no force'})")
    k_tan = float((r.force[-1] - r.force[-2]) / (r.delta[-1] - r.delta[-2]))
    sens = k_tan * d / f_unit
    warning = ""
    if sens > 2.0:
        warning = (f"The drop is {100 * d / L:.0f} % of the free length: a 1 % error in the measured drop changes E by "
                   f"{sens:.1f} %. A lighter weight gives a more reliable number.")
    return dict(E=P / f_unit, E_small_deflection=e_small, force_N=P, sensitivity=sens, warning=warning)
