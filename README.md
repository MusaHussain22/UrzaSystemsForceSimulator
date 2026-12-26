# Helmet Electrode Pusher

Designs 3D-printed spring arms that push each EEG electrode in your helmet toward the scalp,
shows the contact force per electrode live, and exports the parts as STEP files (plus STL for printing).

## Run it

**Windows:** double-click `Start-Helmet-Pusher.bat`.
**Mac / Linux:** double-click `Start-Helmet-Pusher.command` (or run it from a terminal).

The first start creates a private Python environment in `.venv` and installs the libraries
(a few minutes, needs internet once). After that it starts in seconds and opens the app in your
browser at `http://127.0.0.1:8765`. Everything runs on your own computer.

You need 64-bit Python 3.11, 3.12, 3.13 or 3.14 installed (python.org; on Windows tick "Add python.exe
to PATH"). The launcher finds it and tells you if it is missing.

`example_export/` already holds a STEP export of the default design, so you can open
`example_export/HelmetPusher.step` before running anything.

Exported STEP files open directly in SolidWorks (File > Open, pick the assembly STEP): you get an
assembly with every part named and in position.

## What it makes

| Part | Count | Filament | What it does |
|---|---|---|---|
| Hub | 1 | rigid (PETG) | U-shaped frame fitted to the inside of the helmet roof; epoxied in place |
| Arm (cantilever) | 5 | PETG by default | Fz, O1, O2, GND and a mirrored dummy on the left; one foot on the hub |
| Arm (bow) | 3 | TPU 95A by default | Cz, REF, Pz; a foot on each hub rail, a U-turn, then a run to the electrode |
| Cup | 8 | rigid (PETG) | Holds the electrode cartridge; two slotted blades set the depth in 1 mm clicks |
| Puck | 1 | any | Dummy "electrode" for the mirrored left arm so both sides feel the same |
| Coupon | 1 | same as the arms | Straight strip for measuring your filament's real stiffness |

Hardware: M3 screws only. One M3×10 per arm foot (two per bow) into the hub, two M3×8 per cup into
the arm tip. Holes are sized for self-tapping (2.5 mm pilot); none of the screws points at the head.

## How the numbers work

For each electrode you enter the **scalp gap**: how far the electrode face must move from where it
sits now to touch your scalp. The arm is shaped so the electrode rests a little deeper than that
(the *preload*); when you wear the helmet the scalp pushes it back and the bent arm supplies the
force. Each click on the cup adds 1 mm of depth and therefore more force.

Force comes from a large-deflection beam model of each arm, using the filament's stiffness in the
direction the print lines run. Arms are modelled lying on their side so lines run along the arm.

Five filaments are built in: PETG, TPU 95A, PLA, ABS/ASA and Nylon (PA12), with stiffness taken from
manufacturer data sheets (sources are listed in the Filaments tab). Stiffness varies between brands,
and TPU 95A varies about seven-fold (data sheets range from 9 to 67 MPa; the app uses 34). Print the coupon with the
same spool and settings, clamp its tab, hang a known weight from the hole, measure how far the tip
drops, and enter that under **Calibrate**. The app then corrects every force for that filament.

## Printing

* Arms and coupon: lying on their side, as exported (the STL files are already turned that way). No supports.
* Cups: ridged blade on the bed, supports on.
* Hub: underside up, or glue face up on supports.

## Limits you should know about

* Forces are calculated, not measured, and nothing has been printed or tested yet. Until you calibrate
  with the coupon, treat PETG forces as rough and TPU forces as a guess (they can be off by 3x).
* The model is linear-elastic: creep (arms slowly losing force, PLA especially) is not modelled.
* The cup needs room between the electrode and the shell. With a 4 mm click range the electrode has
  to sit at least about 9–12 mm further in than it does now (about 5–8 mm with the click range set
  to 0). The app warns per electrode when your gap is too small.
* The helmet shape was read from the display mesh inside `EEG_Helmet_Assembly-6.SLDASM`, not from
  the original STEP, so the hub's fit to the roof is good to roughly a millimetre. Epoxy fills that.
* The pads and their snap-backers are not modelled as obstacles: the design assumes each pad moves
  inward with its electrode.
* The launchers were tested on Linux only; `Start-Helmet-Pusher.bat` has not been run on Windows yet.

## Checks

`python -m pytest tests` runs 135 tests: the beam solver against textbook cases, the filament table,
the design rules (more depth gives more force, left/right balance, clearances), every part building
as a valid solid, STEP export round trip, and the web app's endpoints and page.
