"""Step-by-step web debugger for the stacking pipeline.

    cd ~/Hand_on_HW3 && .venv/bin/python -u stepper.py        -> opens http://127.0.0.1:8765

Next runs one small step (look, plan, pin, approach, align, descend, close, lift, place-approach, lower, release,
check). Back returns the arm to the pose before the last step and restores the program state, so the same step can be
run again; Redo = Back + Next (move the cubes in between to test that step's stability). Per-step ok/fail counts are
kept for the session. Local only (127.0.0.1), stdlib HTTP server.
"""
import copy, glob, json, os, threading, time, traceback, webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np, cv2
import stack as S, scene_plan as sp, hw

PORT = 8765
STEP_PAUSE = 1.0   # s between steps in run-all: stepping by hand was steadier than back-to-back (12-10)
STEPS = ["look", "plan", "pin", "approach", "align", "descend", "preclose", "close", "retry", "lift",
         "place_approach", "lower", "release", "check", "push"]
CN = {"look": "Look", "plan": "Plan", "pin": "Pin tower top", "approach": "Approach", "align": "Align", "descend": "Descend", "preclose": "Pre-close + re-align",
      "close": "Close", "retry": "Lift + retry", "lift": "Lift", "place_approach": "Move to place", "lower": "Lower",
      "release": "Release", "check": "Check", "push": "Push"}


# ---------------------------------------------------------------- steps: (arm, ctx) -> (ok, message, next step)
def st_look(arm, c):
    want = c["order"][1:] if c["order"][:1] == ["plate"] else c["order"]
    c["scene"] = arm.search(want) if want else arm.tower_memory(arm.overview()); c["pinned"] = []
    pl = arm.plate; c["plate"] = None if pl is None else [round(float(pl["xy"][0]), 3), round(float(pl["xy"][1]), 3)]
    c["plate_yaw"] = None if pl is None else float(pl["yaw"])
    return True, "seen: " + ", ".join(f"{k}{'(L%d)' % v[2] if v[2] else ''} ({v[0][0]:.3f},{v[0][1]:.3f})"
                                     for k, v in c["scene"].items()) + (f"; plate ({c['plate'][0]},{c['plate'][1]})" if c["plate"] else "; no plate"), "plan"


def st_plan(arm, c):
    sc = c["scene"]; order = c["order"]; acts = None
    if order[:1] == ["plate"]:                      # "plate red blue yellow": build that tower IN the plate
        if c["plate"] is None: return False, "no plate seen", "look"
        r = float(np.linalg.norm(c["plate"]))
        if not sp.REACH[0] <= r <= sp.BASE_BAND[1]:   # an unreachable plate left the arm stuck holding a cube (12-10)
            return False, f"plate at {r:.2f} m from the base: move it to 0.18-0.22 m in front of the arm", None
        order = order[1:]
        if order[0] not in sc: return False, f"cannot find {order[0]}", "look"
        if not sp.in_plate(sc[order[0]][0], (c["plate"], c["plate_yaw"])):   # base goes to the plate centre first
            top = sp.on_top_of(sc, order[0])          # something sits on it: take that off first
            done, acts = [], [("move_to_table", top[0], None) if top else ("move_to_plate", order[0], np.asarray(c["plate"]))]
    if acts is None and order:
        done, acts = sp.plan_order(sc, order, relocate=order == c["order"])   # a tower in the plate stays in the plate
        if acts and acts[0][0] == "search": return False, f"cannot find {acts[0][1]}", "look"
        if done is not None and len(done) == len(order): return True, f"done: {done}", None
    elif acts is None:
        _, done, acts = sp.plan_stack(sc, 4)
        if not acts: return True, f"done: {done}", None
    act = acts[0]; c["act"] = act; who = act[1]; c["done"] = list(done or [])
    gyaw, blocker = sp.choose_grasp(sc, who)
    if gyaw is None:
        c["push"] = [x.tolist() for x in sp.push_move(sc, who, blocker)] + [sc[blocker][2]]
        return True, f"{act}: every grasp direction hits {blocker} -> push it first", "push"
    xy, _, lvl = sc[who]
    c.update(cube=who, xy=list(map(float, xy)), lvl=lvl, yaw=float(gyaw + np.pi),
             top=(max(v[2] for v in sc.values()) + 1) * S.SIDE, tries=0, dz=0.0)
    nxt = "pin" if act[0] == "move_onto" and act[2] not in c["pinned"] else "approach"
    return True, f"tower {done} -> {act}, grasp yaw {np.degrees(gyaw):.0f}°", nxt


def st_pin(arm, c):
    onto = c["act"][2]; bxy, byaw, blvl = c["scene"][onto]
    got = arm.look_at(onto, blvl, np.asarray(bxy), byaw)
    if got is None: return False, f"{onto} not seen up close", "look"
    c["scene"] = dict(c["scene"]); c["scene"][onto] = (got[0], got[1], blvl); c["pinned"].append(onto)
    return True, f"{onto} at ({got[0][0]:.3f},{got[0][1]:.3f}), {np.linalg.norm(got[0] - bxy) * 1000:.1f} mm from the overview", "approach"


def st_approach(arm, c):
    lvl = c["lvl"]; c["safe"] = arm.z(max(c["top"], (lvl + 1) * S.SIDE) + S.CLEAR)
    c["rise"] = S.SIDE - S.GRASP_H + S.PRE_CLEAR
    if arm.goal_grip != S.GRIP_OPEN: arm.open(S.GRIP_OPEN)
    c["yaw"] = arm.approach(np.asarray(c["xy"]), c["yaw"], c["safe"], arm.z(lvl * S.SIDE + S.GRASP_H + c["rise"]), exact=True)
    return True, f"above {c['cube']} at pre-grasp height", "align"


def st_align(arm, c):
    got = arm.align(c["cube"], c["yaw"], c["rise"])
    if got is None: return False, "align failed (cube lost / jumped too far)", "look"
    c["yaw"] = float(got)
    if abs(arm.last_dyaw) > S.YAW_TOL:                     # jaws not square: ask Claude
        a = arm.consult("jaws still not square to the cube after aligning",
                        dict(jaw_vs_cube_deg=round(arm.last_dyaw), centre_err_mm=round(arm.last_err, 1)), [arm.last_snap],
                        {"proceed": "close enough: descend and grasp", "rotate90": "turn the jaws 90 deg to the other pair of faces, re-align",
                         "give_up": "stop; re-look at the whole scene"}, "rotate90")
        if a == "give_up": return False, f"jaws not square ({arm.last_dyaw:+.0f}°); Claude: re-look", "look"
        if a == "rotate90": arm.turn90(c["yaw"]); c["yaw"] = arm.R_yaw(); return False, f"jaws not square ({arm.last_dyaw:+.0f}°); Claude: turn 90° and re-align", "align"
    return True, f"aligned: centre off {arm.last_err:.1f} mm, jaw vs cube {arm.last_dyaw:+.0f}°", "descend"


def st_descend(arm, c):
    p, yaw = arm.descend(c["cube"], c["yaw"], c["lvl"], c["rise"], c.get("dz", 0.0)); c["p_grasp"], c["yaw"] = p.tolist(), float(yaw)
    c["at_img"] = arm.snap(f"at_grasp_{c['cube']}")
    return True, f"down in two stages, re-aligning each (align d12_/d0_ in the log); height error {(arm.tcp()[2] - p[2]) * 1000:+.1f} mm", "preclose"


def st_preclose(arm, c):
    c["yaw"] = float(arm.preclose(c["cube"], c["yaw"], c["p_grasp"][2]))
    return True, f"jaws closed to {S.GRIP_PRECLOSE}, aligned once more (align pc_ in the log)", "close"


def st_close(arm, c):
    contact = arm.close(); c["contact"] = contact; arm.snap(f"closed_{c['cube']}_{contact}")
    if contact is None:
        c["tries"] += 1
        if c["tries"] >= 3: return False, "missed (3rd try) -> re-look", "look"
        a = arm.miss_advice(c["cube"], c["tries"] - 1, c.get("at_img"), arm.last_snap_any, 0.0)
        c["retry_how"] = a
        return False, f"missed (try {c['tries']}); Claude suggests: {a}", "look" if a == "give_up" else "retry"
    off = arm.measure_held(c["cube"])
    held = "held cube not seen, placing by the model" if off is None else f"cube sits {np.round(off[:2], 1).tolist()} mm off the model in the jaws, placing by the measurement"
    return True, f"gripped, jaws stopped at {contact:.1f}; {held}", "lift"


def st_retry(arm, c):
    arm.open(); p = np.asarray(c["p_grasp"]); arm.line(np.r_[p[:2], p[2] + c["rise"]], c["yaw"], precise=False)
    how = c.pop("retry_how", "retry")
    if how == "lower": c["dz"] = c.get("dz", 0.0) - .004
    if how == "rotate90": arm.turn90(c["yaw"]); c["yaw"] = arm.R_yaw()
    return True, f"opened, back to pre-grasp height ({how})", "align"


def st_lift(arm, c):
    p = np.asarray(c["p_grasp"]); arm.line(np.r_[p[:2], c["safe"]], c["yaw"], precise=False)
    g = arm.q()[1]
    if g < c["contact"] - S.SQUEEZE / 2 - 1.5: return False, f"dropped (jaws {g:.1f} < {c['contact']:.1f})", "look"
    return True, f"holding (jaws {g:.1f})", "place_approach"


def set_down(arm, c):
    """Put the held cube on free table (away from the plate); returns the spot."""
    spot = sp.free_spot({k: v for k, v in c["scene"].items() if k != c.get("cube")} | ({"_plate": (c["plate"], 0, 0)} if c.get("plate") else {}))
    arm.place_table(np.asarray(spot), arm.R_yaw()); return spot


def st_place_approach(arm, c):
    act = c["act"]
    if act[0] == "move_onto":
        bxy, byaw, blvl = c["scene"][act[2]]; xy, yaw, lvl = list(map(float, bxy)), float(byaw), blvl
    else:
        spot = act[2] if act[2] is not None else sp.free_spot({k: v for k, v in c["scene"].items() if k != c["cube"]}
                                                                         | ({"_plate": (c["plate"], 0, 0)} if c.get("plate") else {}))
        xy, yaw, lvl = list(map(float, spot)), c["yaw"], -1
    c["dest"] = (xy, yaw, lvl + 1)
    try: p, yaw, z_rel, safe = arm.place_hover(np.asarray(xy), yaw, lvl, act[2] if act[0] == "move_onto" else None)
    except ValueError as e:                         # target unreachable: set the cube down on free table, re-look
        spot = set_down(arm, c)
        return False, f"cannot reach the place target ({e}); put {c['cube']} down at ({spot[0]:.3f},{spot[1]:.3f}), re-looking", "look"
    if act[0] == "move_to_plate": z_rel += S.PLATE_DROP
    c.update(p_place=p.tolist(), yaw=float(yaw), z_rel=float(z_rel), safe_place=float(safe))
    return True, f"hovering over {act[2] if act[0] == 'move_onto' else 'free spot'} ({xy[0]:.3f},{xy[1]:.3f}), shifted by the measured in-jaw offset", "lower"


def st_lower(arm, c):
    p, yaw = arm.place_lower(np.asarray(c["p_place"]), c["yaw"], c["z_rel"]); c.update(p_place=list(map(float, p)), yaw=float(yaw))
    return True, f"straight down (last {S.PRE_CLEAR * 1000:.0f} mm slow), z error {(arm.tcp()[2] - c['z_rel']) * 1000:+.1f} mm", "release"


def st_release(arm, c):
    arm.release_up(np.asarray(c["p_place"]), c["yaw"], c["z_rel"], c["safe_place"])
    return True, "opened slowly, first 1 cm up slowly, then clear", "check"


def st_check(arm, c):
    if c["act"][0] == "move_to_plate": return True, f"{c['cube']} dropped into the plate, re-looking", "look"
    xy, yaw, lvl = c["dest"]; seen = arm.locate(c["cube"], lvl, np.asarray(xy), strict=True)
    if seen is None:
        a = arm.check_advice(c["cube"], (np.asarray(xy), yaw, lvl), None)
        return False, f"{c['cube']} (L{lvl}) not seen from above; Claude: {a}", "look"
    err = np.linalg.norm(seen[0] - np.asarray(xy))
    if err > .015:
        if arm.check_advice(c["cube"], (np.asarray(xy), yaw, lvl), seen) != "accept": return False, f"{c['cube']} off by {err * 1000:.1f} mm; Claude: re-look", "look"
        msg = f"(off {err * 1000:.1f} mm, Claude: acceptable)"
    else: msg = ""
    c["scene"] = dict(c["scene"]); c["scene"][c["cube"]] = (seen[0], seen[1], lvl); c["pinned"].append(c["cube"])
    if c["act"][0] == "move_onto": arm.remember_tower((c.get("done") or [c["act"][2]]) + [c["cube"]], seen[0])
    return True, f"{c['cube']} in place, off {err * 1000:.1f} mm {msg}", "plan"


def st_push(arm, c):
    a, b, lvl = c["push"]; arm.push(np.asarray(a), np.asarray(b), lvl)
    return True, "pushed", "look"


FUN = {k: globals()["st_" + k] for k in STEPS}


# ---------------------------------------------------------------- runner
class Runner:
    def __init__(self):
        self.arm = S.Arm()
        self.arm.out = hw.RUNS / datetime.now().strftime("stepper_%m%d_%H%M%S"); self.arm.out.mkdir(parents=True, exist_ok=True)
        self.ctx = dict(order=["red", "yellow", "blue", "green"], scene={}, pinned=[], img=None)
        self.next = "look"; self.hist = []; self.log = []; self.stats = {k: [0, 0] for k in STEPS}
        self.busy = False; self.err = None; self.speed = 0.5; self.lock = threading.Lock()
        orig = S.log                                          # stack.log lines (align iterations etc.) -> web log too
        S.log = lambda *a: (orig(*a), self._say(" ".join(map(str, a)).strip()))

    def _say(self, s): self.log.append(f"[{time.strftime('%H:%M:%S')}] {s}"); self.log = self.log[-200:]

    def _bg(self, fn):
        with self.lock:
            if self.busy: return False
            self.busy = True
        def run():
            self.arm.stop_req = False                         # a Stop pressed earlier must not abort Back / Restart
            try: fn()
            except BaseException as e:
                self.err = repr(e); self._say(f"error: {e!r}"); traceback.print_exc()
                try: self.arm.hold()
                except Exception: pass
            finally: self.busy = False
        threading.Thread(target=run, daemon=True).start(); return True

    def step(self):
        if self.next is None: self._say("finished; press 'Restart' to go again"); return
        name = self.next; self.arm.stop_req = False
        q, g = self.arm.q()
        self.hist.append(dict(step=name, ctx=copy.deepcopy(self.ctx), q=q.tolist(), grip=g, goal_grip=self.arm.goal_grip))
        n0 = len(glob.glob(str(self.arm.out / "*.jpg"))); t = time.time()
        S.SPEED_SCALE = self.speed
        try: ok, msg, nxt = FUN[name](self.arm, self.ctx)
        except (RuntimeError, ValueError) as e:             # bump / unreachable / lost frame: hold, let the user go Back
            self.arm.hold(); ok, msg, nxt = False, f"error {e!r} -> press 'Back' and retry", name
        new = sorted(glob.glob(str(self.arm.out / "*.jpg")), key=lambda p: int(os.path.basename(p).split("_")[0]))[n0:]   # numeric: "100_" sorted before "99_"
        if new: self.ctx["img"] = new[-1]
        self.stats[name][0 if ok else 1] += 1
        self.hist[-1].update(ok=ok, msg=msg, secs=round(time.time() - t, 1))
        self._say(f"{CN[name]}: {'OK' if ok else 'FAIL'} {msg} ({time.time() - t:.1f}s)")
        self.next = nxt; self.err = None

    def back(self):
        if not self.hist: self._say("nothing to go back to"); return
        h = self.hist.pop(); self.ctx = h["ctx"]; self.next = h["step"]
        S.SPEED_SCALE = min(self.speed, 0.5)
        q = np.array(h["q"]); p = self.arm.tcp(); pt = self.arm.planner.tcp(q)[:3, 3]
        if p[2] < pt[2] - .005: self.arm.line(np.r_[p[:2], pt[2]], self.arm.R_yaw(), precise=False)   # up first,
        elif pt[2] < p[2] - .005: self.arm.line(np.r_[pt[:2], p[2]], self.arm.R_yaw(), precise=False) # or over first:
        self.arm.move([q], h["goal_grip"])                                     # never sweep low through the cubes
        self._say(f"back to before '{CN[h['step']]}' (jaws {h['goal_grip']:.0f})")

    def redo(self): self.back(); self.step()

    def run_all(self):
        """Press Next until done, Stop, or 3 failed steps in a row (a FAIL already routes to a re-look/re-plan)."""
        self.stop_req = False; fails = 0; last = None; saves = 0; self._say("Run all: started")
        while self.next is not None and not self.stop_req:
            time.sleep(STEP_PAUSE)                          # let the arm settle like a manual click does
            self.step(); h = self.hist[-1]
            if h.get("ok"):
                if h["step"] != "look": fails = 0           # a look alone is no progress (look/plan-fail looped, 12-10)
                continue
            fails += 1
            if fails >= 3 or h.get("msg") == last:
                if saves < 2 and self.recover(h.get("msg")): saves += 1; fails = 0; last = None; continue
                self._say(f"failing without progress ({h.get('msg')}), run-all halted"); break
            last = h.get("msg")
        self._say("Run all: " + ("stopped" if self.stop_req else "done" if self.next is None else "halted"))

    def recover(self, msg):
        """Run-all is stuck on one failure: Claude picks set-down / re-look / stop instead of just halting."""
        holding = self.next in ("lift", "place_approach", "lower", "release")
        opts = {"relook": "re-perceive the scene and re-plan from scratch", "stop": "stop and wait for the human (e.g. something must be moved by hand)"}
        if holding: opts = {"set_down": "put the held cube down on free table, then re-look and re-plan", **opts}
        a = self.arm.consult("run-all keeps repeating the same failure", dict(failure=msg, next_step=self.next, holding_a_cube=holding, order=self.ctx["order"]),
                             [getattr(self.arm, "last_snap_any", None)], opts, "set_down" if holding else "relook")
        if a == "stop": return False
        try:
            if a == "set_down": xy = set_down(self.arm, self.ctx); self._say(f"Claude: set the held cube down at ({xy[0]:.3f},{xy[1]:.3f})")
        except Exception as e: self._say(f"set-down failed: {e!r}"); return False
        self.next = "look"; self._say(f"Claude recovery: {a} -> Look"); return True

    def stop(self):
        """Stop now: the motion in progress halts (Arm.move raises), auto-run ends after it."""
        self.stop_req = True; self.arm.stop_req = True; self._say("Stop!")

    ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

    def free(self):
        """Torque off on the 5 arm joints (gripper keeps its grip) so the user can pose the arm by hand."""
        self.arm.bus.disable_torque(self.ARM_JOINTS); self._say("arm torque off: hold it, pose it, then press 'Save as … pose'")

    def save_pose(self, kind):
        """Hold the arm where it is (goal = present, torque on) and store that pose as the overview or rest pose."""
        b = self.arm.bus
        b.sync_write("Goal_Position", b.sync_read("Present_Position")); b.enable_torque(self.ARM_JOINTS)
        q = [round(float(v), 1) for v in self.arm.q()[0]]
        key = {"overview": "overview_q", "rest": "rest_q"}[kind]
        st = json.loads(S.STATE.read_text()) if S.STATE.exists() else {}
        st[key] = q
        if kind == "overview": st.pop("overview_dpan", None); S.OVERVIEW = np.array(q)     # search starts here again
        else: S.REST = np.array(q)
        S.STATE.write_text(json.dumps(st, indent=1)); self.arm.state[key] = q
        self._say(f"saved {'overview' if kind == 'overview' else 'rest'} pose {q} (torque on, holding here)")

    def restart(self):
        """Back to the start: clear the step history and move to the saved start (rest) pose."""
        self.next = "look"; self.hist = []; self.ctx.update(scene={}, pinned=[])
        if self.arm.state.pop("tower", None): S.STATE.write_text(json.dumps(self.arm.state, indent=1))   # new scene
        S.SPEED_SCALE = min(self.speed, 0.5)
        p = self.arm.tcp()
        if p[2] < self.arm.z(S.SIDE + S.CLEAR): self.arm.line(np.r_[p[:2], self.arm.z(S.SIDE + S.CLEAR)], self.arm.R_yaw(), precise=False)
        self.arm.move([S.REST], S.GRIP_OPEN)
        self._say(f"Restart: back to the start pose {S.REST.round(1).tolist()}, tower memory cleared, next = Look")

    def state(self):
        last = self.hist[-1] if self.hist else None
        return dict(next=self.next, next_cn=CN.get(self.next, "done"), busy=self.busy, err=self.err, order=self.ctx["order"],
                    log=self.log[-40:], img=os.path.basename(self.ctx["img"]) if self.ctx.get("img") else None,
                    img_dir=self.arm.out.name,
                    last=None if not last else dict(step=CN[last["step"]], ok=last.get("ok"), msg=last.get("msg"), secs=last.get("secs")),
                    history=[CN[h["step"]] + ("" if h.get("ok", True) else " ✗") for h in self.hist][-30:],
                    stats={CN[k]: v for k, v in self.stats.items() if sum(v)}, speed=self.speed,
                    scene={**{k: [round(float(v[0][0]), 3), round(float(v[0][1]), 3), int(v[2])] for k, v in self.ctx["scene"].items()},
                           **({"plate": self.ctx["plate"] + [0]} if self.ctx.get("plate") else {})})


PAGE = r"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>SO101 stepper</title>
<style>
body{font:14px -apple-system,system-ui,sans-serif;margin:16px;background:#f6f6f4;color:#222}
h1{font-size:18px;margin:0 0 10px} .row{display:flex;gap:14px;flex-wrap:wrap}
.card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:10px 12px}
button{font-size:15px;padding:8px 14px;margin:0 6px 6px 0;border-radius:6px;border:1px solid #999;background:#fff;cursor:pointer}
button.main{background:#1f6feb;color:#fff;border-color:#1f6feb} button:disabled{opacity:.4;cursor:default}
img{max-width:100%;border-radius:6px;background:#000} .ok{color:#137333} .fail{color:#c5221f}
#log{font:12px ui-monospace,monospace;white-space:pre-wrap;max-height:260px;overflow:auto}
table{border-collapse:collapse} td,th{padding:2px 8px;border-bottom:1px solid #eee;text-align:left}
.chip{display:inline-block;padding:1px 6px;margin:2px;border-radius:10px;background:#eef}
</style>
<h1>SO101 cube stacking · step debugger</h1>
<div class="card">
 <button id="back">◀ Back</button><button id="next" class="main">Next ▶</button><button id="runall" class="main">▶▶ Run all</button><button id="stop" style="background:#d1242f;color:#fff;border-color:#d1242f">■ Stop</button><button id="redo">⟳ Redo step</button>
 <button id="restart">Restart</button><button id="clear">Clear history + log</button>
 Order (bottom to top; "plate red blue" = stack in the plate): <input id="order" size="28"> <button id="setorder">Set</button>
 Speed: <select id="speed"><option>0.2</option><option>0.3</option><option>0.5</option><option selected>1.0</option></select>
 <button id="quit">Quit (tuck + torque off)</button><br>
 Pose: <button id="free">Arm torque off (pose by hand)</button><button id="saveov">Save as overview pose</button><button id="saverest">Save as rest pose</button>
 <div id="status" style="margin-top:6px"></div>
</div>
<div class="row" style="margin-top:12px">
 <div class="card" style="flex:1 1 560px"><b>Step image</b><br><img id="stepimg"></div>
 <div class="card" style="flex:1 1 480px"><b>Live camera</b><br><img id="live"></div>
</div>
<div class="row" style="margin-top:12px">
 <div class="card" style="flex:1 1 380px"><b>Steps done</b><div id="hist"></div><br><b>Scene</b><div id="scene"></div></div>
 <div class="card" style="flex:1 1 260px"><b>Success / fail per step</b><table id="stats"></table></div>
 <div class="card" style="flex:2 1 480px"><b>Log</b><div id="log"></div></div>
</div>
<script>
const $=id=>document.getElementById(id); let busy=false, lastImg='';
async function post(p){await fetch(p,{method:'POST'}); poll()}
$('next').onclick=()=>post('/next'); $('runall').onclick=()=>post('/runall'); $('stop').onclick=()=>post('/stop'); $('back').onclick=()=>post('/back'); $('redo').onclick=()=>post('/redo');
$('restart').onclick=()=>post('/restart'); $('clear').onclick=()=>post('/clear'); $('quit').onclick=()=>{if(confirm('Quit: tuck the arm and turn torque off?'))post('/quit')};
$('setorder').onclick=()=>post('/order?o='+encodeURIComponent($('order').value));
$('speed').onchange=()=>post('/speed?v='+$('speed').value);
$('free').onclick=()=>{if(confirm('The arm will go limp: hold it first. Continue?'))post('/free')};
$('saveov').onclick=()=>post('/savepose?k=overview'); $('saverest').onclick=()=>post('/savepose?k=rest');
async function poll(){
 const s=await (await fetch('/state')).json(); busy=s.busy;
 for(const b of ['next','runall','back','redo','restart','clear','setorder','free','saveov','saverest']) $(b).disabled=busy;
 $('next').textContent=s.next? 'Next ▶ '+s.next_cn : 'Done';
 if(document.activeElement!==$('order')) $('order').value=s.order.join(' ');
 let st=busy?'<b>Running…</b> ':'';
 if(s.last) st+=`Last <b>${s.last.step}</b>: <span class="${s.last.ok?'ok':'fail'}">${s.last.ok?'OK':'FAIL'}</span> ${s.last.msg||''} (${s.last.secs}s)`;
 if(s.err) st+=` <span class="fail">error ${s.err}</span>`; $('status').innerHTML=st;
 const src=s.img?`/img/${s.img_dir}/${s.img}`:''; if(src&&src!==lastImg){$('stepimg').src=src+'?t='+Date.now(); lastImg=src}
 $('hist').innerHTML=s.history.map(h=>`<span class="chip">${h}</span>`).join('→');
 $('scene').innerHTML=Object.entries(s.scene).map(([k,v])=>`<span class="chip">${k} (${v[0]},${v[1]}) L${v[2]}</span>`).join('');
 $('stats').innerHTML='<tr><th>Step</th><th>OK</th><th>Fail</th></tr>'+Object.entries(s.stats).map(([k,v])=>`<tr><td>${k}</td><td class=ok>${v[0]}</td><td class=fail>${v[1]}</td></tr>`).join('');
 $('log').textContent=s.log.join('\n'); $('log').scrollTop=1e9;
}
setInterval(poll,700); poll();
setInterval(()=>{$('live').src='/live.jpg?t='+Date.now()},400);
</script></html>"""


def serve():
    R = Runner()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def _send(self, code, body, ctype):
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
            self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/": return self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            if u.path == "/state": return self._send(200, json.dumps(R.state(), default=str).encode(), "application/json")
            if u.path == "/live.jpg":
                f = R.arm.cam.frame
                if f is None: return self._send(503, b"", "text/plain")
                return self._send(200, cv2.imencode(".jpg", cv2.resize(f, (640, 360)))[1].tobytes(), "image/jpeg")
            if u.path.startswith("/img/"):
                parts = u.path[5:].split("/")
                if len(parts) == 2 and ".." not in u.path:
                    p = hw.RUNS / parts[0] / parts[1]
                    if p.is_file(): return self._send(200, p.read_bytes(), "image/jpeg" if p.suffix == ".jpg" else "image/png")
            self._send(404, b"", "text/plain")

        def do_POST(self):
            u = urlparse(self.path); q = parse_qs(u.query)
            if u.path == "/next": R._bg(R.step)
            elif u.path == "/runall": R._bg(R.run_all)
            elif u.path == "/stop": R.stop()
            elif u.path == "/back": R._bg(R.back)
            elif u.path == "/redo": R._bg(R.redo)
            elif u.path == "/restart": R._bg(R.restart)
            elif u.path == "/clear":                  # wipe Back history, log and success counts; the arm does not move
                R.hist = []; R.log = []; R.stats = {k: [0, 0] for k in STEPS}; R._say("history and log cleared")
            elif u.path == "/free": R._bg(R.free)
            elif u.path == "/savepose": R._bg(lambda: R.save_pose(q.get("k", ["overview"])[0]))
            elif u.path == "/order": R.ctx["order"] = q.get("o", [""])[0].split(); R._say(f"order = {R.ctx['order'] or 'any 4'}")
            elif u.path == "/speed": R.speed = float(q.get("v", ["1"])[0]); R._say(f"speed x{R.speed}")
            elif u.path == "/quit":
                self._send(200, b"bye", "text/plain")
                def bye():
                    try: R.arm.close_all()
                    finally: os._exit(0)
                threading.Thread(target=bye).start(); return
            self._send(200, b"ok", "text/plain")

    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    url = f"http://127.0.0.1:{PORT}"; print("stepper:", url, flush=True)
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try: srv.serve_forever()
    finally: R.arm.close_all()


if __name__ == "__main__":
    serve()
