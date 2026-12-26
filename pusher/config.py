"""Design parameters: defaults, validation, JSON load/save. Plain dicts so the web UI can edit them."""
from __future__ import annotations
import copy, json, os

SITE_ORDER = ["Fz", "Cz", "REF", "Pz", "O1", "O2", "GND", "GND_L"]
BOW_SITES = ("Cz", "REF", "Pz")

GLOBAL_DEFAULTS = {
    # --- arm section
    "arm_w": 12.0,          # arm width = extrusion depth = height on the print bed
    "foot_len": 16.0,
    "foot_t": 4.0,
    "neck_len": 5.0,        # flexure hinge before the eye block (tilting seat); 0 = off
    "neck_ratio": 0.6,      # neck thickness / arm thickness
    # --- tip / cup
    "eye_len": 9.5,
    "eye_h": 8.0,
    "click_range": 4,       # mm of click travel on the cup (0 = fixed cup, lowest profile)
    "floor_t": 2.2,
    "cup_wall": 2.2,
    "cup_wall_h": 4.0,
    "cup_fit": 0.3,         # diametral clearance on the 22.5 mm cartridge back
    "cup_open_deg": 70.0,   # C opening (wire exit), full angle
    "wire_slot_w": 3.2,
    "blade_t": 3.0,
    "blade_w": 10.0,
    "ridge_h": 0.4,
    "ridge_w": 0.4,
    "pin_tap_d": 2.5,       # M3 self-tapping pilot in the eye block and hub
    "screw_clear_d": 3.4,   # M3 clearance
    # --- hub
    "hub_t": 5.0,
    "glue_gap": 0.4,
    "seat_depth": 0.8,
    "hub_center_y": -31.0,
    "hub_half_w": 58.0,
    "hub_window_half_w": 32.0,
    "bow_foot_x": 44.0,
    "bow_inner_r": 2.5,     # inside radius of the bow's U-turn
    # --- wire management
    "groove_w": 2.2,
    "groove_d": 1.0,
    "post_h": 2.2,
    "post_pitch": 30.0,
    # --- clearances
    "shell_clear": 1.5,
    # --- force targets
    "f_target": 1.5,        # N per electrode
    "f_max": 3.0,           # N comfort limit (hard stop + red warning)
    # --- filaments / printing
    "rigid_filament": "petg",
    "lines": "along",       # print lines relative to the arm: along | across | stacked
    "pretilt": True,        # pre-rotate the tip so the cup is square to the scalp when worn
    # --- coupon
    "coupon_free_len": 70.0,
}

SITE_DEFAULTS = {
    "enabled": True,
    "gap": 14.0,            # mm the electrode face must travel from its CAD position to touch the scalp
    "depth_base": None,     # None = auto (smallest that fits + design deflection)
    "click": 0,
    "t": 2.5,               # arm thickness (bending direction)
    "filament": "tpu_95a",
    "design_defl": 4.0,     # deflection the auto depth aims for
}


# Starting point per electrode: short bows are soft TPU, long cantilevers are PETG (TPU is far too soft for them).
# Thicknesses come from Designer.autosize() at the default gap and target force.
SITE_PRESETS = {
    "Fz": {"filament": "petg", "t": 1.7}, "O1": {"filament": "petg", "t": 3.1}, "O2": {"filament": "petg", "t": 3.0},
    "GND": {"filament": "petg", "t": 4.2}, "GND_L": {"filament": "petg", "t": 4.4},
    "Cz": {"filament": "tpu_95a", "t": 2.6}, "REF": {"filament": "tpu_95a", "t": 2.4}, "Pz": {"filament": "tpu_95a", "t": 2.1},
}


def default_config() -> dict:
    cfg = {"version": 1, "global": copy.deepcopy(GLOBAL_DEFAULTS), "sites": {}, "custom_filaments": [], "calibration": {}}
    for s in SITE_ORDER:
        d = copy.deepcopy(SITE_DEFAULTS)
        d["arm"] = "bow" if s in BOW_SITES else "cantilever"
        d.update(SITE_PRESETS.get(s, {}))
        cfg["sites"][s] = d
    return cfg


def normalize(cfg: dict | None) -> dict:
    """Fill in missing keys from defaults and clamp obviously bad values. Never raises."""
    base = default_config()
    if not cfg:
        return base
    for k, v in (cfg.get("global") or {}).items():
        if k in base["global"]:
            base["global"][k] = v
    for s in SITE_ORDER:
        for k, v in ((cfg.get("sites") or {}).get(s) or {}).items():
            if k in base["sites"][s] and k != "arm":
                base["sites"][s][k] = v
    base["custom_filaments"] = list(cfg.get("custom_filaments") or [])
    base["calibration"] = dict(cfg.get("calibration") or {})
    g = base["global"]
    def clamp(key, lo, hi):
        try:
            g[key] = min(hi, max(lo, float(g[key])))
        except Exception:
            g[key] = GLOBAL_DEFAULTS[key]
    clamp("arm_w", 6, 20); clamp("foot_t", 2.5, 8); clamp("foot_len", 10, 24)
    clamp("neck_len", 0, 10); clamp("neck_ratio", 0.3, 1.0)
    clamp("floor_t", 1.2, 4); clamp("cup_wall", 1.2, 4); clamp("cup_wall_h", 2, 8); clamp("cup_fit", 0, 1.5)
    clamp("cup_open_deg", 30, 150); clamp("blade_t", 2, 5); clamp("hub_t", 3, 8)
    clamp("groove_w", 0, 4); clamp("groove_d", 0, 2); clamp("post_h", 0, 4); clamp("post_pitch", 12, 80)
    clamp("bow_inner_r", 1.5, 8); clamp("f_target", 0.1, 10); clamp("f_max", 0.2, 20)
    g["click_range"] = int(min(16, max(0, round(float(g["click_range"])))))
    if g["lines"] not in ("along", "across", "stacked"):
        g["lines"] = "along"
    for s in SITE_ORDER:
        d = base["sites"][s]
        try:
            d["t"] = min(8.0, max(1.2, float(d["t"])))
            d["gap"] = min(60.0, max(-15.0, float(d["gap"])))
            d["click"] = int(min(g["click_range"], max(0, round(float(d["click"])))))
            d["design_defl"] = min(25.0, max(0.0, float(d["design_defl"])))
            if d["depth_base"] is not None:
                d["depth_base"] = min(80.0, max(0.0, float(d["depth_base"])))
        except Exception:
            base["sites"][s] = dict(copy.deepcopy(SITE_DEFAULTS), arm=d["arm"])
    return base


def load(path: str) -> dict:
    if os.path.exists(path):
        try:
            return normalize(json.load(open(path, encoding="utf8")))
        except Exception:
            pass
    return default_config()


def save(cfg: dict, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf8") as f:
        json.dump(cfg, f, indent=1)
    os.replace(tmp, path)
