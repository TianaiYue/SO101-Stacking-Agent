# SO-101 cube-stacking agent

A real SO-101 follower arm with a wrist camera stacks coloured foam cubes (28 mm) in the order the user gives
(bottom -> top), optionally inside a blue plate. Rules do the normal path; Claude (`claude -p` CLI) is consulted
only when a step fails. Not a learned policy.

## Setup

- Needs the HW1 repo at `~/hands-on-robo` (https://github.com/Azhuan-cqu/hands-on-robo): calibration
  (`pick_place_config.json`, hand-eye JSON, URDF), FK/IK (`pick_place.Planner`), `detect_cube`. `hw.py` puts it on
  `sys.path`. **Do not modify that repo**; everything new lives here.
- Python 3.12 venv at `.venv`: ultralytics 8.4 (YOLOE `yoloe-11s-seg.pt`, auto-downloads), torch, opencv, numpy,
  scipy, lerobot 0.7 (Feetech bus), transformers. Model weights, `runs/`, `captures/` are gitignored.
- Hardware: arm on `/dev/tty.usbmodem*`; wrist camera opened **by name** `Innomaker-U20CAM-1080p-S1` through
  ffmpeg/avfoundation (macOS). Never open a camera by index: index 0 can be the laptop's face camera.
- `stack_state.json` = per-arm calibration state (table TCP z from `stack.py touch`, `grasp_off` in-jaw offset,
  learned place bias, tower memory). Re-run `touch` on a new table; tune `grasp_off` if grasps sit off-centre.

## Run

```
.venv/bin/python -u stepper.py            # web step debugger at http://127.0.0.1:8765 (main way to run)
.venv/bin/python -u stack.py <cmd> > run.log 2>&1   # CLI; redirect, a pipe can hang on ffmpeg (see docstring)
.venv/bin/python test_stack_loop.py       # offline loop test, no hardware
.venv/bin/python scene_plan.py            # planner self-check
```

Stepper: Next / Back (undo, re-opens the jaws) / Run all / Stop. Order box: `red yellow blue green`, or
`plate red blue` = stack inside the plate. "Restart" clears tower memory; "Clear history + log" only clears the page.

## Code map

- `stack.py` — `Arm`: motion (IK via HW1 Planner, `line`, `goto`), perception (`overview`, `search`, `locate`,
  `cube_blobs` = YOLOE + hue vote + metric size filter), `align` (image servo; draws the debug overlay
  `align_view`), grasp, `measure_held`, place (`place_hover` / `place_lower`), `consult` (ask Claude), constants
  at the top (`GRASP_H`, `GRIP_OPEN`, `GRIP_PRECLOSE`, `CUBE_MM`, ...).
- `scene_plan.py` — pure planning, no hardware: `plan_order` (next action, blockers on top, far base relocated
  into `BASE_BAND`), grasp-direction choice by jaw clearance, `push_move`, `free_spot`, `in_plate`.
- `stepper.py` — the web debugger; one function per step (`st_look`, `st_plan`, ... `st_check`), `Runner`
  with history/undo, run-all with Claude recovery on a repeated failure.
- `perceive.py` (detector helpers), `hw.py` (camera, HW1 glue), `sim.py` / `real.py` / `reconstruct.swift` /
  `yolo_train.py` (older experiments).

## Hard-won facts (read before changing behaviour)

- Comfortable top-down reach is 0.16–0.31 m from the base. Placing beyond ~0.25 m lands 3–5 cm outward
  (droop/calibration); a tower base is kept within 0.24 m. Closer than 0.16 m the wrist flex hits its limit.
- Yaw from an oblique view jumps tens of degrees (outline mixes in side faces). `align` only turns the wrist when
  the whole-outline and top-face yaws agree within 8°, and ignores >20° jumps after the first turn. Don't
  restrict alignment to the planner's face pair: the overview yaw is too noisy (tried, broke grasping).
- Place is position-only (pin the tower top empty-handed, measure the held cube, hover, lower, release). Visual
  servoing during the descent chased occlusion noise and made it worse; contact detection on foam misfired.
- In-hand skew under 6° is measurement bias: ignored.
- Wrist roll is limited (`ROLL_HOME ± ROLL_SPAN`) to protect the camera cable.
- Colour is HSV-hue based: lighting changes can mis-label; purple vs red are close.

## Working rules

- Real hardware: don't restart the stepper while a step runs or the arm holds a cube (check `GET /state`:
  `busy`, `next`). Stop it with `POST /quit` (tucks the arm, torque off).
- Verify changes offline first (`test_stack_loop.py`, `scene_plan.py`, saved frames in `runs/`), then on the arm.
