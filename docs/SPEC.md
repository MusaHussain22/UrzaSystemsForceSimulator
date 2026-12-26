# Helmet Electrode Pusher — design + software contract (v1)

All lengths mm, forces N, moduli MPa. World frame = the user's SolidWorks assembly frame:
X = wearer's right, Y = front, Z = up.

## 1. What the device is

An EEG helmet (hard shell, foam pads, 7 gel-electrode cartridges, OpenBCI Cyton pod at the back)
has electrodes that do not reach the scalp. We add 3D-printed parts **inside** the shell:

* **Hub** – one rigid U-shaped frame epoxied to the inner roof of the shell. Its top face is fitted
  to the shell's inner surface. Nothing else on the helmet is modified; nothing goes outside the shell.
* **Arms** – long, thin, compliant printed leaf springs (TPU or PETG), one per electrode.
  Each arm is a *planar* part: a 2D profile extruded across its width, so it prints on its side
  with the print lines running along the arm (strongest direction).
  * *cantilever* arms (Fz, O1, O2, GND and a mirrored dummy on the left) : one foot on the hub.
  * *bow* arms (Cz, REF, Pz, on the midline under the hub): symmetric, a foot on each hub rail,
    electrode in the middle.
* **Cup** – rigid holder at the arm tip. The electrode cartridge back slots into a C-shaped wall;
  the lead wire leaves through a slot in the floor. Two blades with slots straddle the arm's
  *eye block*; M3 screws through the slots thread into the eye block. Sliding the cup along the
  slots sets the depth (1 mm click ridges, scale ticks). The slot end is the max-force hard stop.
* Screws only join the printed parts to each other; none point at the wearer's head.
* Wire grooves along the arms' shell-side face lead toward the hub / back of the head.
* **Test coupon** – a straight strip with the same section as the arms, used to calibrate stiffness.

Per electrode `i`:
* `depth_base_i` – design-time push-in distance of the electrode (toward the scalp, along its axis)
  relative to its position in the user's CAD, with the cup at click 0. Changing it reshapes the arm.
* `click_i` – cup position on the click scale, 0..range (mm). Free depth `D_i = depth_base_i + click_i`.
* `gap_i` – distance the electrode face must travel from its CAD position to touch the scalp.
* deflection `delta_i = max(0, D_i - gap_i)`, contact force `F_i = f_arm_i(delta_i)` from the beam model.

## 2. Package layout (project root `helmet_pusher/`)

```
pusher/config.py      dataclasses + defaults + JSON load/save                    (core)
pusher/helmet.py      radial surface maps, site table                            (core)
pusher/layout.py      hub layout, arm planes, seats                              (core)
pusher/arms.py        arm centrelines -> PartSpec + beam model input             (core)
pusher/parts.py       cup / puck / coupon / hub PartSpecs                        (core)
pusher/design.py      build_design(config) -> Design                             (core)
pusher/mech/          beam.py, section.py, materials.py, bambu.py                (agent A)
pusher/cad/           build.py: PartSpec -> CadQuery solids, STEP/STL export     (agent B)
pusher/server.py, pusher/web/   local web app                                    (agent C)
helmet_data/          radial_maps.npz, sites.json, context_meshes.bin/.json
tests/
```
Python >= 3.10. Runtime deps: numpy, scipy, shapely, cadquery (OCP). Output is STEP (and STL); no SolidWorks automation.
The web UI must work offline (vendor three.js into pusher/web/vendor).

## 3. PartSpec — the one geometry contract (plain JSON-able dicts)

```
PartSpec = {
  "name": "Arm_GND",                 # file-safe, unique
  "kind": "arm"|"cup"|"puck"|"coupon"|"hub",
  "role": "flex"|"rigid",            # which filament slot it uses
  "placement": {"origin":[x,y,z], "x":[..], "y":[..], "z":[..]},   # part-local -> world, orthonormal, right-handed
  "features": [Feature, ...],        # applied in order (kind != "hub")
  "hub": {...},                      # only for kind == "hub", see 3.3
  "print": {"up": [x,y,z], "notes": "..."},   # part-local direction that should point up on the print bed
  "meta": {...}                      # free-form extras (centreline, site name, ...)
}
```

### 3.1 Feature

```
Feature = {
  "name": "Band",
  "op": "add" | "cut",
  "type": "extrude" | "revolve",          # default "extrude"
  "plane": "XY" | "XZ" | "YZ",            # sketch plane in part-local coordinates
  "offset": 0.0,                          # extrude only: sketch-plane offset along the plane normal
  "depth": 12.0,                          # extrude only: > 0, length along +normal starting at offset
  "profile": Profile,
  "axis": [[a1,b1],[a2,b2]],              # revolve only: axis line in sketch coords; full 360 deg
  "pattern": {"dir":[dx,dy,dz], "count": n}   # optional: repeat the feature at k*dir, k = 0..n-1 (part-local)
}
```
Sketch coordinates `(a, b)` map to part-local points as
* plane "XY": `(a, b, offset)`, normal +Z
* plane "XZ": `(a, offset, b)`, normal +Y
* plane "YZ": `(offset, a, b)`, normal +X

A mid-plane extrusion of width W is written as `offset = -W/2, depth = W`.
"revolve" profiles lie on the plane with offset 0 and never cross the axis.

### 3.2 Profile

```
Profile = {"outer": Loop, "holes": [Loop, ...]}
Loop    = {"start": [a,b], "segs": [Seg, ...]}          # closed: last seg ends at start
        | {"circle": {"c": [a,b], "r": r}}
Seg     = {"type":"line", "to":[a,b]}
        | {"type":"arc", "via":[a,b], "to":[a,b]}       # three-point arc
        | {"type":"spline", "pts":[[a,b],...]}          # interpolating spline through pts; last pt is the segment end
```
Loops are simple (non self-intersecting); winding is not guaranteed — builders must not rely on it.

### 3.3 Hub block (kind == "hub")

```
"hub": {
  "grid_x": [x0..], "grid_y": [y0..],      # uniform local sample coordinates
  "top_z": [[...]],                        # len(grid_y) rows x len(grid_x) cols: local z of the hub TOP surface
  "under_z": [[...]],                      # optional, same shape: local z of the hub UNDERSIDE surface (preferred when present)
  "thickness": 5.0,                        # nominal thickness; if under_z is absent, underside = top shifted by -thickness along z
  "outline": Profile,                      # plan view, local XY
  "windows": [Profile, ...],               # through cut-outs, local XY
  "seats": [ {"name":"Arm_GND", "origin":[x,y,z], "u":[..], "n":[..], "w":[..],
              "length": L, "width": Wd, "hole_d": d, "hole": [x,y,z]} ]
}
```
Hub solid = (prism of `outline` minus `windows`) trimmed between the top surface and the underside surface.
Local +Z points toward the shell (up at the roof); the wearer's head is on the -Z side.
Seat: `origin` is the centre of a flat rectangular landing (in hub-local coords). `n` (unit) points
away from the shell, toward the head. Remove all hub material on the +n side of the plane through
`origin` inside the rectangle `|u| <= length/2, |w| <= width/2` (a pocket open toward the head),
then drill a hole of diameter `hole_d` along `-n` through the hub. The hole axis passes through
`hole` when that optional key is present, otherwise through `origin`.

### 3.4 Conventions for arms
Local X,Y span the arm plane, Z is the width direction (the extrusion direction, = print "up").
All arm features are mid-plane (plane "XY") except revolve-cut screw holes whose axes lie in the plane.

## 4. Beam model contract (agent A provides, core consumes)

```
from pusher.mech.beam import ArmModel
m = ArmModel(nodes, t, b, E, G=None, groove=None, clamped=[0], load_node=k, load_dir=(dx,dy))
r = m.solve(delta_max=20.0, steps=40)      # displacement control of load_node along load_dir
r.delta, r.force                            # arrays (mm, N): force component along load_dir resisting the push
r.k0                                        # initial stiffness N/mm
r.force_at(d), r.shape_at(d), r.tip_rotation_at(d), r.max_strain_at(d), r.strain_profile_at(d)
```
* `nodes`: (n,2) centre-line polyline in the arm plane, about 1 mm spacing.
* `t`: per-element in-plane thickness (bending direction), `b`: per-element width (scalar ok).
* `groove`: optional `{"w":..,"d":..}` rectangular wire groove cut into the middle of the width on one face.
* `clamped`: node indices fully fixed (bows clamp both ends). `load_dir`: unit vector, the direction the
  scalp pushes the tip (i.e. minus the electrode axis, in arm-plane coords). The node may slide
  perpendicular to `load_dir` and rotate freely.
* Geometrically non-linear (large deflection) planar beam, linear-elastic material.

Materials: `pusher/mech/materials.py` exposes a filament table with datasheet moduli parallel to the
layers ("XY") and across layers ("Z"), strength, elongation and a source URL per entry;
`effective_modulus(filament, lines="along"|"across"|"stacked", calibration=1.0)`;
Bambu Studio filament-profile import; coupon calibration.

## 5. Helmet data (`helmet_data/`)
* `sites.json`: per electrode `back` (centre of cartridge back face, world), `axis` (unit, toward the head),
  `tip` (gel tip), `shell_gap` (back -> shell inner surface along -axis), `cad_scalp_gap`.
  Cartridge: 22.5 dia at the back, 23.9 max (silicone ring), 26 long.
* `radial_maps.npz`: `center` (3,), `shell_inner`, `shell_outer`, `head`: (181, 360) radius maps;
  row j = elevation (j-90) deg, column i = azimuth i deg (atan2(y,x)), measured from `center`.
* `context_meshes.bin/.json`: decimated meshes (float32 xyz, uint32 triangles) for the viewer;
  `electrode_local/*` are in cartridge-local coords (origin 1.63 mm behind the back face, +z toward head).
