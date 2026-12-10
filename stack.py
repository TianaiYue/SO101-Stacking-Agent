"""Fast 4-cube stacking on the real SO101 over the HW1 calibration / FK / IK / cube detection.
Run from ~/Hand_on_HW3:  .venv/bin/python -u stack.py <cmd> > run.log 2>&1   (redirect: a pipe can hang on ffmpeg)

  overview                 go to the overview pose, detect all cubes (base frame)
  search [colours]         overview, then sweep the base until these colours are found
  touch [x y]              touch-off: lower the closed fingertips onto free table, store TCP z of the table
  pick <color>             pick and lift one cube, then put it back down where it was
  stack [c1 c2 c3 c4]      stack in this order, bottom -> top (default: any 4, reusing a partial tower)
  plan [c1 c2 c3 c4]       module test: overview + plan only (with an order: what it would do next), no other motion
  align <color>            module test: approach + image alignment, then stop above the cube (no grasp)
  place <color> <onto>     module test: pin <onto> empty-handed, pick <color>, put it on <onto>

Debug: STEP=1 pauses before every step (Enter = go, q = quit; run in a terminal, no redirect).
       SLOW=0.3 runs every motion at 30% speed. Example:  STEP=1 SLOW=0.3 .venv/bin/python -u stack.py align red
"""
import json, os, sys, time, argparse, subprocess
from datetime import datetime
import numpy as np, cv2
import hw                                                    # HW1 on sys.path, FFmpegCam (camera by name)
import pick_place as pp                                      # noqa: E402
from handeye_calibration import URDFFK, transform           # noqa: E402
from detect_cube import COLOR_HSV_RANGES                    # noqa: E402

H = hw.HW1
STATE = hw.RUNS.parent / "stack_state.json"                  # measured knobs (touch-off result)
C = dict(json.loads((H / "pick_place_config.json").read_text()), pick_only=False)
# ponytail: calibration knobs for this setup
SIDE = 0.028                 # cube edge (self-consistent estimate from the wrist camera)
GRIP_OPEN = 20               # user-chosen default opening (raw 1523); 0 = jaws closed (raw 1023, re-calibrated 12-09)
GRIP_CLOSED = 0
SQUEEZE = 3                  # extra close after contact (~75 ticks, what 5 units were before the 12-09 re-calibration)
RELEASE_OPEN = 8             # units opened to let go on a stack (~200 ticks): small, so the jaw does not swipe the tower
SLOW = float(os.environ.get("SLOW", 1))   # debug: SLOW=0.3 -> every motion at 30 %
STEP = os.environ.get("STEP") == "1"       # debug: pause before every step
SPEED = 60 * SLOW            # deg/s joint speed cap (HW1: 15)
CUBE_MM = (20, 50, 75)  # mm short side min/max, long side max; oblique edge-of-view cubes measure 39x63, 44x44 (12-10)
CUBE_MM_CLOSE = (10, 62, 85) # up close: cut by jaw/image edge, or oblique (red read 50 x 55 at the far left, 12-10); trays are 77+ x 148
PLATE_DROP = 0.015          # release this much higher over the plate than over the table (tray floor/rim; tune)
PLATE_MM = (70, 250)         # plate/tray: a saturated blob with short side >= 70 mm, long side <= 250 (tray 107 x 117)
GRIP_PRECLOSE = 16           # close to here first (jaw gap ~38 mm for the 28 mm cube, contact was ~9.9), re-align, then close
CLOSE_RATE = 10              # gripper units/s while closing: slow enough to centre the cube instead of knocking it
YAW_TOL = 5
HUE_NEIGHBOURS = {"red": ("orange", "purple"), "orange": ("red", "yellow"), "yellow": ("orange",),
                  "green": (), "blue": ("purple",), "purple": ("blue", "red")}   # what glare can turn a colour into
AGENT = os.environ.get("AGENT", "1") == "1"   # ask Claude (claude CLI, ~6-10 s) at failures only; AGENT=0 = rules only
SPEED_SCALE = 1.0            # runtime speed knob (stepper.py sets it); defaults above are bound at def time
PRE_CLEAR = 0.012            # fingertips this far above the cube top while aligning
CLEAR = 0.030                # free height above the highest thing when moving sideways (45 mm retreated too far)
GRASP_H = 0.013              # fingertip-centre height above a cube's bottom face when grasping (13 gripped too low
                             # once; 15 left the tips ~10 mm up, gripping the top 18 mm only -> cubes tilted in the jaw, 12-10)
RELEASE_GAP = 0.004          # drop height when placing on the stack
OVERVIEW = np.array([0, -62, 38, 94, -107.4])   # camera ~27 cm over the table (was 31): every 12-09/10 cube position
                                                 # >=40 px clear of the image edge AND of the jaws (bottom 230 px); the old
                                                 # pose hid cubes near the base behind the fixed jaw
REST = np.array([1.5, -103.7, -5.3, 105.9, -81.7])    # folded pose the arm sits in unpowered; runs end here, torque off
_st = json.loads(STATE.read_text()) if STATE.exists() else {}   # poses saved from the stepper page override the above
OVERVIEW = np.array(_st.get("overview_q", OVERVIEW), float); REST = np.array(_st.get("rest_q", REST), float)
COLORS = ["green", "blue", "orange", "yellow", "red", "purple"]
XY_BIAS = np.zeros(2)
ROLL_HOME, ROLL_SPAN = -107.4, 100.0   # wrist_roll window (deg) around the overview roll: the camera cable winds past it
FIXED_TIP_G = np.array([-8.9, -0.2, -104.4]) / 1000          # fixed-jaw tip in gripper_link (CAD; verified by projection)
HELD_IN_JAW = 0.013          # after closing, the cube is pushed against the fixed jaw (CAD inner face x=-9.9 mm + half edge)
CUBE_IN_JAW = 0.021          # cube centre from the fixed tip along gripper +x: cube face 8 mm off the fixed jaw
                             # (CAD gap at GRIP_OPEN=20 is ~60 mm, so >=20 mm stays on the moving side)


def log(*a): print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


class Arm:
    def __init__(self):
        self.robot = pp.robot_reader(argparse.Namespace(port=C["port"], robot_id=C["robot_id"], calibration_dir=None, disable_torque=False))
        b = self.bus = self.robot.bus
        raw = b.sync_read("Present_Position", normalize=False)
        b.sync_write("Goal_Position", raw, normalize=False)       # torque-on must not jump to a stale goal
        self.robot.configure()
        h = json.loads((H / C["handeye_json"]).read_text())
        self.fk = URDFFK(H / C["urdf"], offsets=h.get("joint_offsets_deg"))
        self.names = self.fk.names
        self.planner = pp.Planner(self.fk, C, self.robot.calibration)
        self.cam = hw.FFmpegCam()
        self.state = json.loads(STATE.read_text()) if STATE.exists() else {}
        self.table_tcp = self.state.get("table_tcp_z")             # model TCP z when fingertips touch the table
        self.scenes = {}; self.plate = None; self.held_g = None
        self.goal_grip = self.q()[1]
        import threading, perceive
        warm = lambda: perceive.object_masks_fast(np.zeros((720, 1280, 3), np.uint8))       # load + first-run YOLOE
        self.models = threading.Thread(target=warm, daemon=True); self.models.start()
        self.t0 = time.time(); self.timeline = []

    def snap(self, name, img=None):
        """Debug frame into the run folder, numbered in order."""
        if getattr(self, "out", None) is None: return
        self.nsnap = getattr(self, "nsnap", 0) + 1
        path = self.out / f"{self.nsnap:02d}_{name}.jpg"
        cv2.imwrite(str(path), self.frame() if img is None else img)
        with open(self.out / "q.jsonl", "a") as fq: fq.write(json.dumps({"snap": self.nsnap, "name": name, "q": self.q()[0].tolist()}) + "\n")
        self.last_snap_any = str(path)
        return str(path)

    def consult(self, event, facts, images, options, default):
        """Ask Claude to pick ONE of `options` {name: meaning} for a failure `event`, given numbers and snapshots.
        Rules handle the normal path; this runs only when they failed. Any problem (no CLI, timeout, bad answer) ->
        `default`, so the arm never waits on it."""
        if not AGENT: return default
        imgs = [p for p in images if p]
        prompt = (f"You supervise a SO-101 arm stacking {SIDE * 1000:.0f} mm foam cubes, seen by a wrist camera (two white "
                  f"gripper jaws at the bottom of each image; a magenta ring = where the cube centre should be, red dot = "
                  f"where it is). Event: {event}. Facts: {json.dumps(facts, default=str)}. Read these images: {imgs}. "
                  f"Choose ONE action: {json.dumps(options)}. Answer ONLY JSON: "
                  '{"action": "<one of the keys>", "why": "<at most 15 words>"}')
        t = time.time()
        try:
            out = subprocess.run(["claude", "-p", "--model", "sonnet", "--allowedTools", "Read", "--output-format", "text", prompt],
                                 stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60).stdout
            d = json.loads(out[out.index("{"): out.rindex("}") + 1]); a = d.get("action")
        except Exception as e:
            log(f"  agent unavailable ({e!r:.60}) -> {default}"); return default
        if a not in options: log(f"  agent answered {a!r} -> {default}"); return default
        self.mark(f"agent [{event}] -> {a}: {d.get('why', '')} ({time.time() - t:.0f}s)")
        return a

    def pause(self, what):
        """STEP=1: say what is about to happen and wait for Enter (q quits). Otherwise just log it."""
        log(f"  >> {what}")
        if STEP and input("     [Enter 继续 / q 退出] ").strip().lower() == "q": raise KeyboardInterrupt("step mode quit")

    def mark(self, what):
        self.timeline.append((round(time.time() - self.t0, 2), what)); log(f"{time.time() - self.t0:6.1f}s", what)

    # ---------- motion ----------
    def q(self):
        v = self.bus.sync_read("Present_Position", num_retry=3)            # one dropped packet must not end the run
        return np.array([float(v[n]) for n in self.names]), float(v["gripper"])

    def goal(self, arm, grip):
        return dict(zip(self.names, map(float, arm))) | {"gripper": float(grip)}

    def move(self, path, grip=None, speed=SPEED, settle=True, precise=False):
        """One smooth motion through joint waypoints (deg), smoothstep in time, speed-capped."""
        speed = speed * SPEED_SCALE
        grip = self.goal_grip if grip is None else grip
        old, _ = self.q()
        pts = np.vstack([old] + [np.asarray(p, float) for p in path])
        seg = np.abs(np.diff(pts, axis=0)).max(axis=1)
        cum = np.r_[0, np.cumsum(seg)]
        dur = max(.25, cum[-1] / speed * 1.5, abs(grip - self.goal_grip) / 80)   # smoothstep peak speed = 1.5x mean
        n = max(2, int(dur * 50)); g0 = self.goal_grip
        for k, u in enumerate(np.linspace(0, 1, n + 1)[1:]):
            t = time.time(); s = 3 * u * u - 2 * u * u * u
            cmd = pts[-1] if cum[-1] == 0 else np.array([np.interp(s * cum[-1], cum, col) for col in pts.T])
            if getattr(self, "stop_req", False): self.hold(); raise RuntimeError("stopped by user")
            self.bus.sync_write("Goal_Position", self.goal(cmd, g0 + (grip - g0) * s), num_retry=3)
            if k % 5 == 4 and np.abs(self.q()[0] - cmd).max() > 15:
                self.hold(); raise RuntimeError("tracking error >15 deg (collision?)")
            time.sleep(max(0, dur / n - (time.time() - t)))
        self.goal_grip = grip
        if settle: self.settle(pts[-1], grip, *((1.2, 1.2, 3) if precise else ()))
        return pts[-1]

    def settle(self, target, grip, timeout=.6, tol=2.5, boosts=1):
        """Wait until within tol deg; push the goal past the target by the measured error (gravity droop at full
        reach is 1-2 cm at the fingertips) up to `boosts` times."""
        t, n, goal = time.time(), 0, np.array(target, float)
        while time.time() - t < timeout:
            err = self.q()[0] - target
            if np.abs(err).max() < tol: return
            if n < boosts and np.abs(err).max() < 10 and time.time() - t > .15 + .2 * n:
                goal = np.clip(goal - err, self.planner.lo, self.planner.hi)
                self.bus.sync_write("Goal_Position", self.goal(goal, grip)); n += 1
            time.sleep(.03)

    def hold(self):
        self.bus.sync_write("Goal_Position", self.bus.sync_read("Present_Position"))

    def R(self, yaw):
        x = np.array([np.cos(yaw), np.sin(yaw), 0]); z = np.array([0., 0., -1.])
        return np.column_stack([x, np.cross(z, x), z])

    def ik(self, T, seeds):
        """HW1's residual (position x100, rotation, tiny seed pull) from several seeds; no 60-deg-jump guard
        (overview -> grasp legitimately moves wrist_flex > 60 deg). Returns the solution nearest seeds[0]."""
        from scipy.optimize import least_squares
        lo, hi = self.planner.lo, self.planner.hi
        best = None
        for seed in seeds:
            seed = np.clip(seed, lo + 1e-6, hi - 1e-6)
            def res(q):
                A = self.planner.tcp(q)
                return np.r_[(A[:3, 3] - T[:3, 3]) * 100, cv2.Rodrigues(T[:3, :3].T @ A[:3, :3])[0].ravel(), (q - seed) * .003]
            r = least_squares(res, seed, bounds=(lo, hi), max_nfev=200, ftol=1e-9, xtol=1e-9, gtol=1e-9)
            A = self.planner.tcp(r.x)
            if np.linalg.norm(A[:3, 3] - T[:3, 3]) > .003: continue
            if np.degrees(abs(np.arctan2(np.cross(A[:2, 0], T[:2, 0]), A[:2, 0] @ T[:2, 0]))) > 4: continue
            # ^ position-only check let a roll-limited solution through 44 deg off the asked yaw (blue, 12-10)
            if abs(r.x[4] - ROLL_HOME) > ROLL_SPAN: continue          # protect the camera cable
            try: self.planner.clearance(r.x)
            except ValueError: continue
            cost = np.abs(r.x - seeds[0]).max()
            if best is None or cost < best[0]: best = (cost, r.x)
        return None if best is None else best[1]

    def solve(self, p, yaw, seed=None, exact=False):
        """IK for a top-down TCP pose; tries the 4 square-symmetric yaws, keeps the one with least joint travel."""
        seed = self.q()[0] if seed is None else np.asarray(seed, float)
        pan = -np.degrees(np.arctan2(p[1], p[0]))            # lerobot pan: + = robot's right (-y)
        seeds = [seed] + [np.array([pan, l, e, 70, r]) for l, e in ((10, 20), (-20, 40)) for r in (-107, -60, -150)]
        best = None
        for group in ([seed], seeds):                    # extra seeds only if the current pose leads nowhere
            # ponytail: exact yaw outside the roll window falls back to yaw+pi (jaws swap sides, not re-checked by scene_plan)
            for k in ((0, 2) if exact else range(4)):
                q = self.ik(transform(self.R(yaw + k * np.pi / 2), p), group)
                if q is None: continue
                cost = np.abs(q - seed).max()
                if best is None or cost < best[0]: best = (cost, q, yaw + k * np.pi / 2)
            if best is not None: break
        if best is None and exact:
            log(f"  yaw {np.degrees(yaw):.0f} unreachable (wrist roll window) -> trying the other face pair")
            return self.solve(p, yaw, seed, exact=False)
        if best is None: raise ValueError(f"unreachable {np.round(p, 3)}")
        return best[1], best[2]

    def goto(self, p, yaw, grip=None, speed=SPEED, exact=False):
        q, yaw = self.solve(p, yaw, exact=exact); self.move([q], grip, speed); return yaw

    def line(self, p, yaw, grip=None, speed=SPEED * .6, precise=True):
        """Straight vertical/short TCP line (IK every 5 mm) from where the TCP is now; precise settle at the end."""
        q, _ = self.q()
        rows, _ = self.planner.segment(self.planner.tcp(q), transform(self.R(yaw), p), q)
        self.move(rows, grip, speed, precise=precise)

    def tcp(self):
        return self.planner.tcp(self.q()[0])[:3, 3]

    def fine_z(self, p, yaw):
        """After a vertical descent: measure the TCP height and command the difference once (gravity droop left the
        fingers 2-4 mm low at grasp). Capped at 4 mm."""
        dz = p[2] - self.tcp()[2]                  # half the error: line() already boosts against droop, so the
        if abs(dz) > .001: self.line(np.r_[self.tcp()[:2], p[2] + np.clip(.5 * dz, -.004, .004)], yaw)   # full error overshot (-3.8 -> +2.7 mm)

    # ---------- gripper ----------
    def grip_to(self, target, rate=CLOSE_RATE):
        """Ramp the gripper goal to `target` at `rate` units/s (no contact logic)."""
        g = self.goal_grip
        while abs(g - target) > 1e-6:
            if getattr(self, "stop_req", False): raise RuntimeError("stopped by user")
            g = target if abs(target - g) <= rate * .03 else g + np.sign(target - g) * rate * .03
            self.bus.write("Goal_Position", "gripper", g); time.sleep(.03)
        self.goal_grip = target

    def close(self, rate=CLOSE_RATE):
        """Close slowly (ramped goal); contact = the jaws stay >2 units behind the moving goal, or they stall above the
        closed end. Returns contact opening or None (empty)."""
        g, hist, t = self.goal_grip, [], time.time()
        while time.time() - t < 4:
            g = max(GRIP_CLOSED, g - rate * .03); self.bus.write("Goal_Position", "gripper", g)
            time.sleep(.03); hist.append(self.q()[1])
            if hist[-1] - g > 2.0: break                                   # held back by the cube
            if g <= GRIP_CLOSED and len(hist) >= 5 and np.ptp(hist[-5:]) < .4: break
        self.goal_grip = g
        pos = hist[-1]
        if pos < GRIP_CLOSED + 3: return None
        self.goal_grip = max(GRIP_CLOSED, pos - SQUEEZE)
        self.bus.write("Goal_Position", "gripper", self.goal_grip)
        return pos

    def open(self, to=GRIP_OPEN):
        self.bus.write("Goal_Position", "gripper", to); self.goal_grip = to; time.sleep(.25)

    # ---------- vision ----------
    def frame(self, after=0.15):
        return self.cam.fresh(after)                        # a frame exposed after the arm stopped

    def table_vis(self):
        """Table height for ray casting, in the SAME FK frame as the TCP: the touch-off contact height (fingertip
        frame). HW1's table_z_m (-18 mm) is 13 mm below it, which pushed every ray-cast cube ~1-3 cm short."""
        return self.table_tcp if self.table_tcp is not None else C["table_z_m"]

    def scene_for(self, color, level):
        key = (color, level)
        if key not in self.scenes:
            c = dict(C, table_z_m=self.table_vis() + level * SIDE, cube=dict(C["cube"], color=color, side_mm=SIDE * 1000))
            self.scenes[key] = pp.Scene(c, self.fk)
        return self.scenes[key]

    def overview(self, colors=None, pose=None):
        """Find cubes from a high pose: YOLOE boxes, one cube per box, colour by hue (perceive) -> xy on the table.
        Two cubes closer than one edge cannot both be on the table: the one with the bigger visible area is on
        top; its xy is recomputed one level up. Returns {colour: (xy, yaw, level)}."""
        pose = OVERVIEW if pose is None else pose
        self.move([pose], GRIP_OPEN)
        f = self.frame(0.4)          # after a long move the 10 fps camera still delivers mid-motion frames for ~0.3 s:
                                     # the first overview from REST put red 14 cm off and invented a stack
        self.models.join()
        import perceive
        cubes = perceive.find_cubes(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), accept=self.size_ok(self.table_vis() + .5 * SIDE))
        sc = self.scene_for(COLORS[0], 0)
        T = self.fk(dict(zip(self.names, self.q()[0]))) @ sc.X
        xy = lambda d, lvl: sc.pixel_to_plane(T, d["center"], self.table_vis() + (lvl + .5) * SIDE)[:2]
        def yaw_of(d, lvl):
            cnt = max(cv2.findContours(d["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[::4, 0]
            P = np.array([sc.pixel_to_plane(T, p, self.table_vis() + (lvl + .5) * SIDE)[:2] for p in cnt], np.float32)
            return float(np.radians(cv2.minAreaRect(P)[2]))
        seen = {}
        for col, d in cubes.items():
            try: seen[col] = [xy(d, 0), yaw_of(d, 0), 0]
            except ValueError: pass                         # ray above the horizon (side sweep views): not on the table
        for a in seen:
            for b in seen:
                if a < b and np.linalg.norm(seen[a][0] - seen[b][0]) < SIDE:
                    top = a if cubes[a]["area"] > cubes[b]["area"] else b
                    try: seen[top] = [xy(cubes[top], 1), yaw_of(cubes[top], 1), 1]
                    except ValueError: pass
        plate = self.find_plate(f, T, sc, [d["mask"] for d in cubes.values()])
        if plate is not None: self.plate = plate
        if colors: seen = {k: v for k, v in seen.items() if k in colors}
        cv2.imwrite(str(hw.RUNS / "overview_last.png"), f); self.snap("overview", f)
        view = f.copy()
        for col, d in cubes.items():
            m = d["mask"].astype(np.uint8)
            cv2.drawContours(view, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (255, 255, 255), 2)
            txt = col if col not in seen else f"{col} L{seen[col][2]} ({seen[col][0][0]:.3f},{seen[col][0][1]:.3f})"
            cv2.putText(view, txt, tuple(np.int32(d["center"]) + [-60, -15]), 0, .7, (255, 255, 255), 2)
        if plate is not None:
            cv2.drawContours(view, cv2.findContours(plate["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], -1, (0, 255, 255), 3)
            ys, xs = np.nonzero(plate["mask"])
            cv2.putText(view, f"plate ({plate['xy'][0]:.3f},{plate['xy'][1]:.3f})", (int(xs.mean()) - 80, int(ys.mean())), 0, .7, (0, 255, 255), 2)
        cv2.imwrite(str(hw.RUNS / "overview_annot.jpg"), view); self.snap("overview_annot", view)
        self.mark("overview: " + ", ".join(f"{k}{'(on top)' if v[2] else ''} {np.round(v[0], 3).tolist()}" for k, v in seen.items()))
        return {k: tuple(v) for k, v in seen.items()}

    def find_plate(self, f, T, sc, cube_masks):
        """The plate/tray: biggest saturated blob (cubes masked out) whose table footprint is plate-sized (PLATE_MM)
        -> dict(xy, yaw, size_mm, mask) or None. Colour-agnostic; YOLOE zero-shot did not find it reliably."""
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        m = ((hsv[..., 1] > 60) & (hsv[..., 2] > 60)).astype(np.uint8)
        for cm in cube_masks: m[cm] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        best = None
        for i in sorted(range(1, n), key=lambda i: -st[i, cv2.CC_STAT_AREA]):
            if st[i, cv2.CC_STAT_AREA] < 3000: break
            cnt = max(cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[::4, 0]
            try: P = np.array([sc.pixel_to_plane(T, p, self.table_vis() + .01)[:2] for p in cnt], np.float32)
            except ValueError: continue
            (cx, cy), (w, h), a = cv2.minAreaRect(P)
            if PLATE_MM[0] <= min(w, h) * 1000 and max(w, h) * 1000 <= PLATE_MM[1]:
                best = dict(xy=np.array([cx, cy]), yaw=float(np.radians(a)), size_mm=(round(min(w, h) * 1000), round(max(w, h) * 1000)), mask=lab == i)
                break
        if best: self.mark(f"plate at {np.round(best['xy'], 3).tolist()}, {best['size_mm'][0]} x {best['size_mm'][1]} mm")
        return best

    def search(self, wanted):
        """Overview, then sweep the pan if some wanted colour is not in view; merge what each view finds. Starts at
        the pan offset that last saw everything (stored), so a mat on the other side costs one look, not four."""
        last = self.state.get("overview_dpan", 0); self.plate = None
        found = {}
        for dpan in [last] + [d for d in (0, -25, 25, -50, 50) if d != last]:
            pose = OVERVIEW + np.array([dpan, 0, 0, 0, 0])
            view = self.overview(pose=pose)
            for k, v in view.items():               # "on top" is only judged when a view sees BOTH cubes, so a higher
                if k not in found or v[2] > found[k][2]: found[k] = v   # level from a later view wins (12-10: view 1
                                                    # missed red under yellow, view 2 saw the stack, merge kept view 1)
            if all(c in view for c in wanted) and dpan != last:   # one view saw everything: start there next time
                self.state["overview_dpan"] = dpan; STATE.write_text(json.dumps(self.state, indent=1))
            found = self.tower_memory(found)            # a cube under the tower top is hidden from every view
            if all(c in found for c in wanted): break
        return found

    def remember_tower(self, colors, xy):
        """What we stacked, bottom->top (survives restarts): the bottom cubes are invisible once covered."""
        self.state["tower"] = dict(colors=list(colors), xy=[float(xy[0]), float(xy[1])])
        STATE.write_text(json.dumps(self.state, indent=1))

    def tower_memory(self, scene):
        """Fill in remembered cubes that no view can see, when the remembered top is still where we left it
        (4 cm: the overview projects a raised cube onto the table plane, shifting it 1-3 cm)."""
        m = self.state.get("tower")
        if not m or len(m["colors"]) < 2: return scene
        cols, top = m["colors"], m["colors"][-1]
        if top not in scene or np.linalg.norm(np.asarray(scene[top][0]) - m["xy"]) > .04: return scene
        if all(c in scene for c in cols): return scene    # all visible = believe the eyes: purple had fallen off red,
                                                          # 3.4 cm from the tower, and memory re-stacked it (12-10)
        wrong = [c for i, c in enumerate(cols) if c not in scene or scene[c][2] != i
                 or np.linalg.norm(np.asarray(scene[c][0]) - m["xy"]) > .04]
        scene = dict(scene); yaw = scene[top][1]       # top still there -> the whole remembered tower is: a half-hidden
        for i, c in enumerate(cols): scene[c] = (np.asarray(m["xy"]), yaw, i)   # layer read as a loose cube made the
        log(f"  memory: tower {cols} (overview had {wrong} wrong/hidden)")       # plan put yellow on red again (12-10)
        return scene

    def size_ok(self, z_mid, mm=None):
        """mask -> bool: is its outline, on the plane z_mid (base frame) seen from the current pose, cube-sized?
        Real cubes measure 30-35 x 30-45 mm (side faces add), a jaw-occluded one 23 x 30; trays / boards / small
        bits are rejected. Bounds are a knob (CUBE_MM)."""
        sc = self.scene_for(COLORS[0], 0); T = self.fk(dict(zip(self.names, self.q()[0]))) @ sc.X
        def ok(mask):
            cs = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            if not cs: return False
            try: P = np.array([sc.pixel_to_plane(T, p, z_mid)[:2] for p in max(cs, key=len)[::4, 0]], np.float32)
            except ValueError: return False
            w, h = sorted(cv2.minAreaRect(P)[1])
            lo, hi, long_ = mm or CUBE_MM
            return lo <= w * 1000 <= hi and h * 1000 <= long_
        return ok

    def cube_blobs(self, frame, color, near=None, z_mid=None):
        """[(centroid_px, area, mask)] for `color`: YOLOE box mask (whole cube, glare-white top included) when found,
        else the HSV blobs, else (near = expected pixel) the YOLOE cube nearest it whatever its colour: up close the
        wrist camera blows out (red top read H13 S54 V255 = orange, 12-10), but which cube it is was settled in the
        overview -- here only where it is matters."""
        import perceive
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        ok = self.size_ok(z_mid, CUBE_MM_CLOSE) if z_mid is not None else (lambda m: True)
        allc = perceive.find_cubes(rgb, accept=ok); d = allc.get(color)
        if d is not None: return [(d["center"], d["area"], d["mask"])]
        blobs = [b for b in self.color_blobs(frame, color) if ok(b[2])]
        if blobs or near is None: return blobs
        cands = [(np.argwhere(m)[:, ::-1].mean(0), int(m.sum()), m) for m in perceive.object_masks_fast(rgb, conf=0.02) if ok(m)]
        other = [v["mask"] for k, v in allc.items() if k not in HUE_NEIGHBOURS.get(color, ())]   # a confidently
        cands = [b for b in cands if np.linalg.norm(b[0] - near) < 250        # other-coloured cube is not ours: the pin
                 and not any((b[2] & m).sum() > .5 * b[1] for m in other)]   # of a covered red measured the yellow on it
        return [min(cands, key=lambda b: np.linalg.norm(b[0] - near))] if cands else []

    def color_blobs(self, frame, color):
        """HSV colour mask (HW1 presets) -> connected components [(centroid_px, area, mask)]."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV); m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in COLOR_HSV_RANGES[color]: m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m)
        return [(cents[i], stats[i, cv2.CC_STAT_AREA], lab == i) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 800]

    def locate(self, color, level, xy_guess, strict=False, max_d=.06):
        """One close look: the blob of `color` nearest the guess -> (xy at cube mid-height, yaw) or None."""
        f = self.frame(); q = self.q()[0]
        sc = self.scene_for(color, 0); T = self.fk(dict(zip(self.names, q))) @ sc.X
        z_mid = self.table_vis() + (level + .5) * SIDE
        pc = np.linalg.inv(T) @ np.r_[xy_guess, z_mid, 1]
        near = cv2.projectPoints(pc[:3].reshape(1, 1, 3), np.zeros(3), np.zeros(3), sc.K, sc.D)[0].ravel() if pc[2] > 0 else None
        blobs = self.cube_blobs(f, color, None if strict else near, z_mid)   # strict: no any-colour fallback
        if not blobs: self.snap(f"lost_{color}{level}", f); return None
        pts = []
        for c, area, mask in blobs:
            try: pts.append((np.linalg.norm(sc.pixel_to_plane(T, c, z_mid)[:2] - xy_guess), c, mask))
            except ValueError: pass
        if not pts: return None
        dist, c, mask = min(pts, key=lambda t: t[0])
        if dist > max_d: self.snap(f"far_{color}{level}", f); return None
        # yaw: min-area rectangle of the silhouette outline, measured on the table plane
        cnt = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[::4, 0]
        P = np.array([sc.pixel_to_plane(T, p, z_mid)[:2] for p in cnt], np.float32)
        yaw = np.radians(cv2.minAreaRect(P)[2])
        xy = sc.pixel_to_plane(T, c, z_mid)[:2]
        view = f.copy(); cv2.drawContours(view, [cnt.reshape(-1, 1, 2).astype(np.int32)], -1, (0, 0, 255), 3)
        cv2.circle(view, tuple(np.int32(c)), 8, (0, 0, 255), -1); self.snap(f"see_{color}{level}", view)
        return xy, yaw

    def project_g(self, p_g):
        """gripper_link point -> pixel (hand-eye + intrinsics only; no FK translation involved)."""
        sc = self.scene_for(COLORS[0], 0); Xi = np.linalg.inv(sc.X)
        pc = Xi[:3, :3] @ p_g + Xi[:3, 3]
        return cv2.projectPoints(pc.reshape(1, 1, 3), np.zeros(3), np.zeros(3), sc.K, sc.D)[0].ravel()

    def ray_g(self, px, n_g, c_g):
        """Pixel ray (gripper frame) intersected with the plane through c_g with normal n_g."""
        sc = self.scene_for(COLORS[0], 0)
        u = cv2.undistortPoints(np.array([[px]], np.float64), sc.K, sc.D).reshape(2)
        o, r = sc.X[:3, 3], sc.X[:3, :3] @ np.array([u[0], u[1], 1.0])
        return o + r * (n_g @ (c_g - o)) / (n_g @ r)

    def align(self, color, yaw, rise, below=0.0, tag="", in_jaw=CUBE_IN_JAW, iters=5, turn=True, z=None):
        """Image-based servo at the current height: drive the `color` blob centroid to the pixel where a cube sits
        between the jaws. rise = how far the gripper is above the grasp height; below = extra cube stack offset
        (place: the target cube is one cube below the held one). Only hand-eye/intrinsics + FK rotation are used."""
        cmd = self.tcp()[:2].copy()              # integrated command: measured+delta never beat the servo deadband
                                                  # (4 mm steps left the error at 8.8 -> 8.8 -> 9.3 mm, 12-10)
        turned = False                            # set once the wrist has turned onto the cube
        z = self.tcp()[2] if z is None else z     # hold THIS height: re-basing on the measured (drooped) TCP each step
        for it in range(iters):                   # ratcheted the gripper down (descent ended 4.5-6.9 mm low, 12-10)
            f = self.frame(); q = self.q()[0]
            Tbg = self.fk(dict(zip(self.names, q))); Rbg = Tbg[:3, :3]
            down_g = Rbg.T @ np.array([0, 0, -1.])
            x_g = np.array([1., 0, 0]) - down_g * down_g[0]; x_g /= np.linalg.norm(x_g)   # closing axis, levelled
            off = self.state.get("grasp_off", [0, 0])
            c_g = FIXED_TIP_G + (in_jaw + off[0]) * x_g + off[1] * np.cross(down_g, x_g) - .001 * down_g \
                  + (rise + below) * down_g
            goal = self.project_g(c_g)
            blobs = self.cube_blobs(f, color, near=goal, z_mid=(Rbg @ c_g + Tbg[:3, 3])[2])
            if not blobs: self.snap(f"lost_{tag}{color}", f); return None
            near = [b for b in blobs if np.linalg.norm(b[0] - goal) < 300] or blobs
            c, _, mask = max(near, key=lambda b: b[1])             # largest piece near the goal = the cube, not a face fragment
            err_px = np.linalg.norm(c - goal)
            delta_g = self.ray_g(c, down_g, c_g) - c_g
            dw = Rbg @ delta_g; dw[2] = 0
            # cube yaw relative to the jaw: min-area rectangle of the outline on the cube-centre plane
            cnt = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[::4, 0]
            Pw = np.array([(Rbg @ self.ray_g(p, down_g, c_g))[:2] for p in cnt], np.float32)
            cube_yaw = np.radians(cv2.minAreaRect(Pw)[2])
            v = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 2]             # cross-check with the top face (brighter half)
            mb = mask.astype(bool)                                      # the HSV fallback gives uint8 masks
            top = cv2.morphologyEx((mb & (v >= np.percentile(v[mb], 50))).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
            ct = cv2.findContours(top, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
            yaw_ok = False; d_ot = None; ctop = max(ct, key=cv2.contourArea) if ct else None
            if ct:
                Pt = np.array([(Rbg @ self.ray_g(p, down_g, c_g))[:2] for p in ctop[::4, 0]], np.float32)
                d_ot = (cv2.minAreaRect(Pt)[2] - cv2.minAreaRect(Pw)[2] + 45) % 90 - 45; yaw_ok = abs(d_ot) < 8
            # ponytail: outline and top face agreeing within 8 deg was right on 50 saved frames; when they disagree
            # (oblique view, -33 vs -1, +15 vs -37) don't turn the wrist on that frame
            cur = self.R_yaw()                                  # actual jaw heading (FK), not the commanded yaw
            dyaw = self.turn_for((cube_yaw - cur + np.pi / 4) % (np.pi / 2) - np.pi / 4)   # nearest face: the stable version.
            if turned and abs(dyaw) > np.radians(20): log(f"  align {tag}{color} it{it}: yaw jump {np.degrees(dyaw):+.0f} ignored"); dyaw = 0.0
            if not yaw_ok and dyaw: log(f"  align {tag}{color} it{it}: yaw {np.degrees(dyaw):+.0f} ambiguous (outline vs top face), not turning"); dyaw = 0.0
            # ponytail: after the first turn a >20 deg jump is outline noise (oblique far-left view read -23, +53, +43, 12-10)
            # ponytail: keeping the planned face pair (12-10) made the noisy close-up yaw pick 30-170 deg turns; reverted
            yaw = cur
            log(f"  align {tag}{color} it{it}: {err_px:.0f} px = {np.linalg.norm(dw) * 1000:.1f} mm, dyaw {np.degrees(dyaw):.0f}")
            self.last_snap = self.snap(f"align_{tag}{color}_{it}", self.align_view(f, mask, ctop, goal, c, c_g, x_g, it, dw, dyaw, d_ot))
            err = np.linalg.norm(dw)
            nxt = ("done" if err < .003 and abs(dyaw) < np.radians(YAW_TOL) else "abort (jump too large)" if err > .08 else
                   f"turn wrist {np.degrees(dyaw):.0f} deg" if turn and abs(dyaw) >= np.radians(YAW_TOL) else
                   f"move {(0.8 if err > .015 else 0.5) * err * 1000:.1f} mm")
            self.pause(f"align {tag}{color} it{it}: error {err * 1000:.1f} mm, yaw {np.degrees(dyaw):.0f} deg -> {nxt}")
            self.last_dyaw, self.last_err = float(np.degrees(dyaw)), float(err * 1000)
            if err < .003 and abs(dyaw) < np.radians(YAW_TOL): break   # 3 mm is well inside the 8 mm fixed-jaw margin;
                                                                 # chasing 8 px made it hunt around the goal
            if err > .08: log("  align: jump too large, stop"); return None
            if turn and abs(dyaw) >= np.radians(YAW_TOL):    # rotate in place first: rotating moves the goal pixel,
                yaw = yaw + dyaw; turned = True; self.line(np.r_[cmd, z], yaw); continue   # so re-measure before translating
            gain = 0.8 if err > .015 else 0.6                # small steps near the goal: 0.8 overshot once close
            cmd = cmd + gain * dw[:2]
            self.line(np.r_[cmd, z], yaw)   # Precise settle is required:
                                                            # 2.5 deg tolerance is ~1 cm at the tip, so without the droop
                                                            # boost 1-2 cm corrections never landed (124->87->106->94 px)
        return yaw

    def servo(self, color, level, xy, yaw, z_hover):
        """Look-move until two consecutive close looks agree within 2 mm (max 3 moves)."""
        for it in range(3):
            got = self.locate(color, level, xy)
            if got is None: log(f"  servo {color}@{level}: not seen"); return xy, yaw
            nxy, nyaw = got
            step = np.linalg.norm(nxy - xy)
            log(f"  servo {color}@{level} it{it}: moved estimate {step * 1000:.1f} mm")
            xy, yaw_c = nxy, nyaw
            yaw = yaw_c + np.round((yaw - yaw_c) / (np.pi / 2)) * np.pi / 2   # same wrist side
            if step < .002: break
            yaw = self.goto(np.r_[xy + XY_BIAS, z_hover], yaw)
        return xy, yaw

    # ---------- skills ----------
    def z(self, height):                                    # model TCP z for a fingertip height above the table
        assert self.table_tcp is not None, "run: stack.py touch"
        return self.table_tcp + height

    def shift(self, yaw, off):
        """Gripper-frame horizontal offset (along R's x, y columns) -> base-frame xy."""
        R = self.R(yaw); return R[:2, 0] * off[0] + R[:2, 1] * off[1]

    def approach(self, xy, yaw, safe, z_low, exact=False):
        """Over the top at `safe` and down to `z_low` in ONE smooth motion (no stop in between)."""
        q1, yaw = self.solve(np.r_[xy, safe], yaw, exact=exact)
        q2, _ = self.solve(np.r_[xy, z_low], yaw, seed=q1, exact=True)
        self.move([q1, q2]); return yaw

    def pick(self, color, xy, yaw, level=0, top=0.0, exact=False):
        """top: highest thing to clear on the way (m above table)."""
        safe = self.z(max(top, (level + 1) * SIDE) + CLEAR)
        rise = SIDE - GRASP_H + PRE_CLEAR                                     # fingertips just above the cube top
        if self.goal_grip != GRIP_OPEN: self.open(GRIP_OPEN)
        # ponytail: straight down to pre-grasp (12 mm over same-level tops); a taller neighbour within the overview
        # error (1-3 cm) would be hit -- add a hover-and-look stop if towers end up next to targets
        self.pause(f"pick {color}: one motion to pre-grasp over {np.round(xy, 3).tolist()} (level {level})")
        yaw = self.approach(xy, yaw, safe, self.z(level * SIDE + GRASP_H + rise), exact)
        contact, dz = None, 0.0
        for attempt in range(3):                      # a miss retries right here: rise to pre-grasp, look, go again
            got = self.align(color, yaw, rise)
            if got is None: break
            yaw = got
            if abs(self.last_dyaw) > YAW_TOL:         # jaws not square to the cube: the one thing that must be right
                a = self.consult("jaws still not square to the cube after aligning",
                                 dict(jaw_vs_cube_deg=round(self.last_dyaw), centre_err_mm=round(self.last_err, 1)), [self.last_snap],
                                 {"proceed": "close enough: descend and grasp", "rotate90": "turn the jaws 90 deg to the other pair of faces, re-align",
                                  "give_up": "stop; re-look at the whole scene"}, "rotate90")
                if a == "give_up": break
                if a == "rotate90": self.turn90(yaw); yaw = self.R_yaw(); continue
            self.pause(f"descend {rise * 1000:.0f} mm to grasp height, re-aligning on the way")
            p_grasp, yaw = self.descend(color, yaw, level, rise, dz)
            self.pause("pre-close the gripper and re-align"); yaw = self.preclose(color, yaw, p_grasp[2])
            self.pause(f"close the gripper (TCP z error {(self.tcp()[2] - p_grasp[2]) * 1000:+.1f} mm)")
            g_before = self.q()[1]; meas = self.tcp()
            at = self.snap(f"at_grasp_{color}")
            contact = self.close()
            log(f"  grasp try {attempt}: target {np.round(p_grasp * 1000).tolist()} measured {np.round(meas * 1000).tolist()} mm, "
                f"grip before {g_before:.1f} contact {contact}")
            closed = self.snap(f"closed_{color}_{contact}")
            self.pause(f"grasp try {attempt}: {'contact at ' + format(contact, '.1f') if contact is not None else 'EMPTY -> rise and retry'}")
            if contact is not None: self.measure_held(color); break
            self.open(); self.line(np.r_[p_grasp[:2], p_grasp[2] + rise], yaw, precise=False)
            if attempt == 2: break
            a = self.miss_advice(color, attempt, at, closed, (meas[2] - p_grasp[2]) * 1000)
            if a == "give_up": break
            if a == "lower": dz -= .004
            if a == "rotate90": self.turn90(yaw); yaw = self.R_yaw()
        if contact is None:
            self.line(np.r_[self.tcp()[:2], safe], yaw, precise=False); return None
        self.line(np.r_[p_grasp[:2], safe], yaw, precise=False)
        if self.q()[1] < contact - SQUEEZE / 2 - 1.5:
            return None
        return yaw

    def miss_advice(self, color, attempt, at_img, closed_img, z_err_mm):
        """Claude's call on an empty grasp: what to change for the next try (rules alone repeated the same miss)."""
        return self.consult("the gripper closed on nothing",
                            dict(cube=color, attempt=attempt + 1, last_jaw_vs_cube_deg=round(getattr(self, "last_dyaw", 0)),
                                 last_align_err_mm=round(getattr(self, "last_err", 0), 1), tcp_z_error_mm=round(z_err_mm, 1)),
                            [at_img, closed_img],
                            {"retry": "same again: rise, re-align, grasp", "lower": "retry with the fingers 4 mm lower",
                             "rotate90": "turn the jaws 90 deg to the other pair of faces, re-align, grasp",
                             "give_up": "stop; re-look at the whole scene and re-plan"}, "retry")

    def check_advice(self, color, new, seen):
        """Claude's call on a place check that failed the 15 mm rule: good enough, or re-look."""
        off = None if seen is None else round(float(np.linalg.norm(seen[0] - new[0])) * 1000, 1)
        return self.consult("the placed cube is not where the rule expects",
                            dict(cube=color, level=new[2], offset_mm=off, rule="offset <= 15 mm, cube seen"),
                            [getattr(self, "last_snap_any", None)],
                            {"accept": "it sits on the tower well enough; continue", "relook": "re-perceive the scene and re-plan"}, "relook")

    def turn90(self, yaw):
        """Rotate the jaws 90 deg in place, the way the wrist-roll window allows."""
        for d in (np.pi / 2, -np.pi / 2):
            try: self.line(self.tcp(), yaw + d); return
            except (RuntimeError, ValueError): pass
        log("  turn90: neither direction reachable")

    def descend(self, color, yaw, level, rise, dz=0.0):
        """Pre-grasp (aligned) -> grasp height in two stages, re-centring on the cube after each: descending alone
        drifted the cube ~100 px off its predicted spot (12-10: aligned at 25 mm, off target at 0). Lateral-only
        corrections once the fingers are around the cube; a cube lost from view up close keeps the last alignment.
        Returns (grasp point, yaw)."""
        for r in (rise * .5, 0.0):
            p = self.tcp(); p[2] = self.z(level * SIDE + GRASP_H) + r + dz
            self.line(p, yaw, GRIP_OPEN)
            if r == 0: self.fine_z(p, yaw)
            got = self.align(color, yaw, r, tag=f"d{r * 1000:.0f}_", iters=3, turn=r > 0, z=p[2])
            if got is not None: yaw = got
        p = self.tcp(); p[2] = self.z(level * SIDE + GRASP_H) + dz
        return p, yaw

    def align_view(self, f, mask, ctop, goal, c, c_g, x_g, it, dw, dyaw, d_ot):
        """Debug picture of one align step: what was measured and what the servo aims at."""
        v = f.copy(); I = lambda p: tuple(int(round(x)) for x in p)
        cm = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)
        cv2.drawContours(v, [cm], -1, (0, 255, 0), 2)                                              # green: cube outline
        cv2.drawContours(v, [np.int32(cv2.boxPoints(cv2.minAreaRect(cm)))], -1, (0, 255, 255), 2)  # yellow: outline box
        if ctop is not None: cv2.drawContours(v, [np.int32(cv2.boxPoints(cv2.minAreaRect(ctop)))], -1, (255, 255, 0), 2)  # cyan: top face
        a, b = self.project_g(c_g - .03 * x_g), self.project_g(c_g + .03 * x_g)
        cv2.line(v, I(a), I(b), (255, 0, 255), 2)                                                  # magenta: jaw closing axis
        cv2.circle(v, I(goal), 12, (255, 0, 255), 3); cv2.circle(v, I(c), 8, (0, 0, 255), -1)       # target / cube centre
        cv2.arrowedLine(v, I(c), I(goal), (255, 255, 255), 2, tipLength=.2)
        agree = "?" if d_ot is None else f"{d_ot:+.0f}"
        for i, t in enumerate([f"it{it}  err {np.linalg.norm(dw) * 1000:.1f} mm  turn {np.degrees(dyaw):+.0f} deg  outline-vs-top {agree} deg",
                               "green outline  yellow outline box  cyan top face  magenta jaw axis/target  red centre"]):
            cv2.putText(v, t, (12, 32 + 30 * i), 0, .8, (0, 0, 0), 4); cv2.putText(v, t, (12, 32 + 30 * i), 0, .8, (255, 255, 255), 2)
        return v

    def preclose(self, color, yaw, z=None):
        """Close part way (jaws a few mm off the cube), look once more, centre the cube between them (lateral only)."""
        self.grip_to(GRIP_PRECLOSE)
        got = self.align(color, yaw, 0.0, tag="pc_", iters=2, turn=False, z=z)
        return yaw if got is None else got

    def measure_held(self, color):
        """Right after closing: where does the cube really sit in the jaws? Gripper-frame centre -> self.held_g (used by
        held_offset when placing). The model (flush with the fixed jaw) was 2-7 mm off, grasp to grasp (12-10)."""
        q = self.q()[0]; Tbg = self.fk(dict(zip(self.names, q))); Rbg = Tbg[:3, :3]
        down_g = Rbg.T @ np.array([0, 0, -1.]); x_g = np.array([1., 0, 0]) - down_g * down_g[0]; x_g /= np.linalg.norm(x_g)
        model = FIXED_TIP_G + HELD_IN_JAW * x_g - .001 * down_g
        f = self.frame(); self.held_g = None
        b = self.cube_blobs(f, color, near=self.project_g(model))
        if not b: log(f"  held {color}: not seen, using the model"); return None
        meas = self.ray_g(b[0][0], down_g, model); off = (meas - model) * 1000
        view = f.copy(); cv2.circle(view, tuple(np.int32(self.project_g(model))), 12, (255, 0, 255), 3)
        cv2.circle(view, tuple(np.int32(b[0][0])), 8, (0, 0, 255), -1); self.snap(f"held_{color}", view)
        if np.linalg.norm(off) > 12: log(f"  held {color}: {np.round(off, 1).tolist()} mm off the model?! using the model"); return None
        import perceive
        m = b[0][2]; own = np.zeros_like(m)                  # only this colour's pixels: the box can take in the cube
        own[m] = perceive.color_of_pixels(cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[m]) == color   # below (purple + red, 12-10)
        if own.sum() > .5 * m.sum(): m = cv2.morphologyEx(own.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cnt = max(cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[::4, 0]
        Pw = np.array([(Rbg @ self.ray_g(p, down_g, meas))[:2] for p in cnt], np.float32)
        dy = (np.degrees(np.radians(cv2.minAreaRect(Pw)[2]) - self.R_yaw()) + 45) % 90 - 45
        self.held_dyaw = np.radians(dy) if 6 <= abs(dy) < 30 else 0.0   # <6: noise (always read +3/+4, 12-10); 15 threw
                                                                          # away a real -15 deg purple skew
        self.held_g = meas; self.held_color = color; log(f"  held {color}: {np.round(off, 1).tolist()} mm from the model (gripper frame), skew {dy:+.0f} deg")
        return off

    def held_world(self, q=None):
        """Base-frame centre of the held cube at pose q (the in-jaw position measured after closing, else the model)."""
        q = self.q()[0] if q is None else q
        Tbg = self.fk(dict(zip(self.names, q))); Rbg = Tbg[:3, :3]
        down_g = Rbg.T @ np.array([0, 0, -1.])
        x_g = np.array([1., 0, 0]) - down_g * down_g[0]; x_g /= np.linalg.norm(x_g)
        c_g = self.held_g if getattr(self, "held_g", None) is not None else FIXED_TIP_G + HELD_IN_JAW * x_g
        return Rbg @ c_g + Tbg[:3, 3]

    def held_offset(self):
        """Base-frame xy from the TCP to the centre of the held cube, at the current pose (measured if we could)."""
        q = self.q()[0]
        return (self.held_world(q) - self.planner.tcp(q)[:3, 3])[:2]

    def look_at(self, color, level, xy, yaw):
        """Empty-handed hover over a cube and one close look -> (xy, yaw) or None. Used to pin the tower top BEFORE
        picking the next cube: once a cube is in the jaws it hides the top from the wrist camera."""
        self.pause(f"pin {color}: hover empty-handed over {np.round(xy, 3).tolist()} and look")
        yaw = self.goto(np.r_[xy, self.z((level + 1) * SIDE + CLEAR)], yaw, GRIP_OPEN)
        got = self.locate(color, level, xy, strict=True, max_d=.03)   # a stand-in cube 5.6 cm off got the tower smashed
        if got is None and self.state.pop("tower", None): STATE.write_text(json.dumps(self.state, indent=1)); log("  tower memory dropped (top not there)")
        self.pause(f"pin {color}: {'at ' + str(np.round(got[0], 3).tolist()) if got else 'NOT SEEN'}")
        return got

    def place_hover(self, xy, yaw, level, base=None):
        """Hover high over the target, then shift so the held CUBE (not the TCP) is over xy. level = the cube we put it
        on (-1 = table; any yaw then). Returns (cube-over-target TCP xy, yaw, release z, safe z)."""
        safe = self.z((level + 2) * SIDE + CLEAR)
        z_rel = self.z((level + 1) * SIDE + GRASP_H + RELEASE_GAP)          # held cube's bottom just above the top
        cur = self.R_yaw()
        if level >= 0: yaw = yaw - getattr(self, "held_dyaw", 0.0)       # held cube square to the one below
        yaw = cur if level < 0 else yaw + np.round((cur - yaw) / (np.pi / 2)) * np.pi / 2   # same faces, least turn
        yaw = self.goto(np.r_[xy, safe], yaw, exact=True)
        p = np.asarray(xy) - self.held_offset() - (np.asarray(self.state.get("place_bias", [0, 0])) if level >= 0 else 0)
        self.place_goal = np.asarray(xy, float)
        self.line(np.r_[p, safe], yaw)
        return p, yaw, z_rel, safe

    def place_lower(self, p, yaw, z_rel):
        """Straight down; the last PRE_CLEAR slowly; droop-corrected height. Position-based only: the version that
        stacked 4 (12-10). Vision while lowering chased noise and a contact detector fired in free air (+12 mm)."""
        self.line(np.r_[p, z_rel + PRE_CLEAR], yaw)
        self.line(np.r_[p, z_rel], yaw, speed=SPEED * .3); self.fine_z(np.r_[p, z_rel], yaw)
        e = (self.held_world()[:2] - self.place_goal) * 1000                # where FK says the held cube is, just before release
        log(f"  place low: held cube vs target {np.round(e, 1).tolist()} mm (FK), tcp z err {(self.tcp()[2] - z_rel) * 1000:+.1f} mm")
        self.snap("place_low", self.frame())
        return p, yaw

    def release_up(self, p, yaw, z_rel, safe):
        """Open a little (don't swipe the stack), then the first centimetre up slowly, then clear."""
        self.grip_to(min(GRIP_OPEN, self.goal_grip + RELEASE_OPEN))
        self.held_g = None; self.held_dyaw = 0.0
        self.line(np.r_[p, z_rel + .01], yaw, self.goal_grip, speed=SPEED * .3, precise=False)
        self.line(np.r_[p, safe], yaw, self.goal_grip, precise=False)

    def place(self, base_color, level, xy, yaw):
        """Put the held cube on the `level`-th cube at xy (pinned empty-handed beforehand; level -1 = table).
        Position-based (the held cube hides the target) but from the MEASURED cube-in-jaw position."""
        self.pause(f"place onto {base_color or 'table'}: hover over {np.round(xy, 3).tolist()}")
        p, yaw, z_rel, safe = self.place_hover(xy, yaw, level, base_color)
        self.pause(f"place: lower the held cube"); p, yaw = self.place_lower(p, yaw, z_rel)
        self.pause("place: release"); self.release_up(p, yaw, z_rel, safe)
        return xy, yaw

    def place_table(self, xy, yaw):
        """Put the held cube down on free table at xy."""
        self.place(None, -1, xy, yaw)

    def push(self, start, end, level=0):
        """Closed-gripper push along start->end (base xy) at half-cube height; lifts clear afterwards."""
        u = (end - start) / np.linalg.norm(end - start); yaw = np.arctan2(u[1], u[0]) + np.pi / 2  # fingers across the push
        safe = self.z((level + 1) * SIDE + CLEAR)
        self.open(GRIP_CLOSED)
        yaw = self.goto(np.r_[start, safe], yaw)
        self.line(np.r_[start, self.z(level * SIDE + SIDE / 2)], yaw)
        self.line(np.r_[end, self.z(level * SIDE + SIDE / 2)], yaw, speed=SPEED * .3)
        self.line(np.r_[end, safe], yaw)
        self.open(GRIP_OPEN)

    def recover(self):
        """After a failed action: stop, let go, rise 5 cm straight up (or go to the overview if that fails)."""
        self.hold(); self.open(GRIP_OPEN)
        try: self.line(self.tcp() + [0, 0, .05], self.R_yaw(), precise=False)
        except (RuntimeError, ValueError): self.move([OVERVIEW], GRIP_OPEN, speed=SPEED * .5)

    def turn_for(self, dyaw, period=np.pi / 2):
        """Turning by dyaw or dyaw -/+ period aligns the jaws equally (a cube is 4-fold symmetric; period pi keeps the
        jaws on the same face pair). Pick the smaller turn the wrist-roll window allows (a 44 deg misalignment sat at
        the roll limit, 12-10)."""
        q = self.q()[0]; qq = q.copy(); qq[4] += 1
        x0, x1 = self.planner.tcp(q)[:3, 0], self.planner.tcp(qq)[:3, 0]
        sgn = np.sign((np.arctan2(x1[1], x1[0]) - np.arctan2(x0[1], x0[0]) + np.pi) % (2 * np.pi) - np.pi + 1e-9)   # +1 deg roll -> yaw direction
        opts = sorted([dyaw, dyaw - np.sign(dyaw) * period], key=abs)
        for d in opts:
            roll = q[4] + sgn * np.degrees(d)
            if abs(roll - ROLL_HOME) <= ROLL_SPAN and self.planner.lo[4] <= roll <= self.planner.hi[4]: return d
        return opts[0]

    def R_yaw(self):
        """Current TCP yaw (closing axis heading in the base frame)."""
        x = self.planner.tcp(self.q()[0])[:3, 0]; return float(np.arctan2(x[1], x[0]))

    def touch(self, xy=(0.22, 0.0)):
        """Lower closed fingertips in 2 mm steps; contact = joint tracking error rises above free-air baseline."""
        self.open(GRIP_CLOSED)
        z = self.planner.tcp(self.q()[0])[2, 3]
        p = np.array([xy[0], xy[1], C["table_z_m"] + 0.06])
        yaw = self.goto(p, 0.0)
        errs = []
        while p[2] > C["table_z_m"] - 0.04:
            p[2] -= 0.002
            q, _ = self.solve(p, yaw)
            self.move([q], speed=10, settle=False); time.sleep(.25)
            e = np.abs(self.q()[0] - q)[1:4].sum()
            errs.append(e)
            base = np.median(errs[:5]) if len(errs) >= 5 else None
            log(f"  tcp z {p[2]*1000:6.1f} mm  err {e:.2f}")
            if base is not None and e > base + 1.5:
                p[2] += 0.002
                self.table_tcp = float(p[2])
                self.state["table_tcp_z"] = self.table_tcp; STATE.write_text(json.dumps(self.state, indent=1))
                log(f"table contact at model TCP z = {self.table_tcp*1000:.1f} mm (config table_z_m {C['table_z_m']*1000:.1f})")
                self.goto(p + [0, 0, .05], yaw)
                return self.table_tcp
        raise RuntimeError("no contact found")

    def close_all(self):
        """Park folded, then torque off so the arm can be moved by hand between runs."""
        try: self.move([REST], self.q()[1], speed=SPEED * .5)
        finally:
            self.cam.release(); self.bus.disconnect(disable_torque=True)


def stack(arm, order=None, n=4):
    """Closed loop: perceive -> plan -> ONE action -> update. order = colours bottom->top (e.g. the user's "1 2 3 4");
    None = any 4, reusing whatever partial tower exists. The scene is updated from what we just did (cubes we did not
    touch have not moved; align fixes small drift), and only re-perceived at the start, after a miss, a push, a failed
    place check, or before declaring DONE."""
    import scene_plan as sp
    arm.mark(f"start, order {order}")
    fails, scene, pinned = 0, None, set()                   # pinned: colours whose xy came from a close look
    for step in range(20):
        if scene is None:
            scene = arm.search(order) if order else arm.tower_memory(arm.overview()); pinned = set()
        if order:
            done, actions = sp.plan_order(scene, order)
            if actions and actions[0][0] == "search": arm.mark(f"cannot find {actions[0][1]}"); break
            finished = done is not None and len(done) == len(order)
        else:
            _, done, actions = sp.plan_stack(scene, n)
            finished = not actions
        if finished:                             # each place was already checked from right above it
            arm.mark("DONE" if done is not None and len(done) >= (len(order) if order else n) else f"stuck {done}"); break
        act = actions[0]; arm.mark(f"tower {done} -> {act}"); arm.pause(f"next action: {act}")
        c = act[1]
        gyaw, blocker = sp.choose_grasp(scene, c)
        if gyaw is None:
            a, b = sp.push_move(scene, c, blocker); arm.mark(f"push {blocker} away from {c}")
            arm.push(a, b, scene[blocker][2]); scene = None; continue
        xy, _, lvl = scene[c]
        top = (max(v[2] for v in scene.values()) + 1) * SIDE
        if act[0] == "move_onto" and act[2] not in pinned:      # held cube will hide it: measure it now
            bxy, byaw, blvl = scene[act[2]]
            try: seen = arm.look_at(act[2], blvl, np.asarray(bxy), byaw)
            except (RuntimeError, ValueError): seen = None
            if seen is None: arm.mark(f"cannot pin {act[2]} -> re-perceive"); scene = None; continue
            scene = dict(scene); scene[act[2]] = (seen[0], seen[1], blvl); pinned.add(act[2])
            arm.mark(f"pinned {act[2]} at {np.round(seen[0], 3).tolist()}")
        try:
            got = arm.pick(c, np.asarray(xy), gyaw + np.pi, lvl, top=top, exact=True)   # TCP x = -gripper x
            arm.mark(f"pick {c}: {'ok' if got is not None else 'MISS'}")
            if got is not None:
                if act[0] == "move_onto":
                    bxy, byaw, blvl = scene[act[2]]
                    arm.place(act[2], blvl, np.asarray(bxy), byaw)
                    new = (np.asarray(bxy), byaw, blvl + 1)
                else:
                    spot = act[2] if act[2] is not None else sp.free_spot({k: v for k, v in scene.items() if k != c})
                    arm.place_table(np.asarray(spot), got)
                    new = (np.asarray(spot), got, 0)
        except (RuntimeError, ValueError) as e:                  # tracking error (bump), unreachable, lost camera frame
            arm.mark(f"action failed: {e!r} -> recover, re-perceive"); arm.recover(); got = None
        if got is None:
            fails += 1; scene = None
            if fails >= 3: raise RuntimeError("3 failed actions in a row")
            continue
        fails = 0
        seen = arm.locate(c, new[2], new[0], strict=True)                                # we are right above it: one look
        if seen is None or np.linalg.norm(seen[0] - new[0]) > .015:
            if arm.check_advice(c, new, seen) != "accept":
                arm.mark(f"check {c}: not where it should be -> re-perceive"); scene = None; continue
            if seen is None: scene = None; continue
        scene = dict(scene); scene[c] = (seen[0], seen[1], new[2]); pinned.add(c)   # the check look pins the new top
        if act[0] == "move_onto": arm.remember_tower((done or [act[2]]) + [c], seen[0])
        arm.mark(f"done {act}")
    arm.move([OVERVIEW], GRIP_OPEN)
    arm.mark("end")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "help": print(__doc__); sys.exit()
    arm = Arm()
    arm.out = out = hw.RUNS / datetime.now().strftime(f"{cmd}_%H%M%S"); out.mkdir(parents=True, exist_ok=True)
    try:
        if cmd == "overview": arm.overview()
        elif cmd == "search": arm.search(sys.argv[2:] or COLORS)
        elif cmd == "touch": arm.touch(tuple(map(float, sys.argv[2:4])) if len(sys.argv) > 3 else (0.22, 0.0))
        elif cmd == "align":                                   # module 3: approach + align, stop above the cube
            c = sys.argv[2]; xy, yaw, lvl = arm.search([c])[c]
            rise = SIDE - GRASP_H + PRE_CLEAR
            yaw = arm.approach(np.asarray(xy), yaw, arm.z((lvl + 1) * SIDE + CLEAR), arm.z(lvl * SIDE + GRASP_H + rise))
            got = arm.align(c, yaw, rise); arm.mark(f"align {c}: {'converged' if got is not None else 'FAILED'}")
            arm.pause("aligned: check the last align_*.jpg (red dot on the magenta ring) -> go back")
        elif cmd == "pick":                                    # module 4: pick, lift, put back where it was
            c = sys.argv[2]; xy, yaw, lvl = arm.search([c])[c]
            got = arm.pick(c, np.asarray(xy), yaw, lvl); arm.mark(f"pick {c}: {'ok' if got is not None else 'MISS'}")
            if got is not None: arm.pause("put it back"); arm.place_table(np.asarray(xy), got)
        elif cmd == "place":                                   # module 5: pin target, pick, place, check
            c, onto = sys.argv[2], sys.argv[3]; seen = arm.search([c, onto])
            bxy, byaw, blvl = seen[onto]
            pin = arm.look_at(onto, blvl, np.asarray(bxy), byaw)
            if pin is None: raise RuntimeError(f"cannot see {onto} up close")
            xy, yaw, lvl = seen[c]
            got = arm.pick(c, np.asarray(xy), yaw, lvl, top=(blvl + 1) * SIDE)
            arm.mark(f"pick {c}: {'ok' if got is not None else 'MISS'}")
            if got is not None:
                arm.place(onto, blvl, pin[0], pin[1])
                chk = arm.locate(c, blvl + 1, pin[0])
                err = None if chk is None else np.linalg.norm(chk[0] - pin[0])
                arm.mark(f"place {c} on {onto}: " + ("NOT SEEN on top" if err is None else f"offset {err * 1000:.1f} mm"))
        elif cmd == "stack": stack(arm, sys.argv[2:] or None)
        elif cmd == "plan":
            import scene_plan as sp
            order = sys.argv[2:]
            sc = arm.search(order) if order else arm.overview()
            if order: done, acts = sp.plan_order(sc, order); arm.mark(f"plan {order}: done {done}, next {acts}")
            else: base, tower, acts = sp.plan_stack(sc); arm.mark(f"plan: base {base} tower {tower} actions {acts}")
            for c in sc: arm.mark(f"  {c}: grasp options " + str([(round(min(cl, 1) * 1000), round(float(np.degrees(y))), w) for cl, y, w in sp.grasp_options(sc, c)]))
    except BaseException as e:
        arm.mark(f"FAILED: {e!r}"); arm.hold(); raise
    finally:
        (out / "timeline.json").write_text(json.dumps(arm.timeline, indent=1))
        arm.close_all()
