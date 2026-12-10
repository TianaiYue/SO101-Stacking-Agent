"""Agent-facing robot tools over ~/hands-on-robo (HW1 calibrated pick/place skill). No changes to that repo.
Run with: ~/hands-on-robo/.venv/bin/python hw.py <cmd>

  look                 no motion: detect every cube color + the blue tray from the current pose, print base-frame xyz
  pick <color>         grasp and lift that cube (HW1 pipeline: observe -> plan -> refine -> contact-checked grasp)
  place <color>        pick that cube and put it in the blue tray
"""
import atexit, json, re, sys, subprocess, threading, time
from datetime import datetime
from pathlib import Path
import numpy as np, cv2

HW1 = Path.home() / "hands-on-robo"
sys.path.insert(0, str(HW1))
import pick_place as pp                                  # noqa: E402
from handeye_calibration import URDFFK                   # noqa: E402
from detect_cube import COLOR_HSV_RANGES                 # noqa: E402

CAMERA = "Innomaker-U20CAM-1080p-S1"


def camera_name(sub=CAMERA):
    """Exact avfoundation name of the first VIDEO device containing `sub` (names can carry trailing spaces).
    Never open by index: indices drift and have opened the FaceTime camera."""
    out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                         capture_output=True, text=True).stderr.split("audio devices")[0]
    names = re.findall(r"\] \[\d+\] (.*)", out)
    hit = [n for n in names if sub.lower() in n.lower() and "facetime" not in n.lower()]
    if not hit: raise RuntimeError(f"no video device matching {sub!r}; found {names}")
    return hit[0]
RUNS = Path(__file__).resolve().parent / "runs"
COLORS = ["red", "orange", "yellow", "green", "blue", "purple"]  # cyan overlaps green+blue, skip


class FFmpegCam:
    """cv2.VideoCapture stand-in that opens the camera by NAME (avfoundation indices drift: index 1 once
    opened the built-in FaceTime camera). A reader thread keeps only the newest frame, so read() is never stale."""

    def __init__(self, name=CAMERA, width=1280, height=720):
        self.name, self.w, self.h, self.frame, self.n, self.t_frame, self.p = name, width, height, None, 0, 0.0, None
        atexit.register(self.release)   # before _start: a failed start must not leave ffmpeg orphaned
        self._start()
        time.sleep(1.0)  # auto-exposure settle

    def _start(self):
        if self.p: self.p.kill(); self.p.wait()
        self.p = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "fatal", "-f", "avfoundation",
                                   "-pixel_format", "uyvy422", "-framerate", "30", "-video_size", f"{self.w}x{self.h}",
                                   "-i", camera_name(self.name), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        threading.Thread(target=self._pump, args=(self.p,), daemon=True).start()
        t, n0 = time.time(), self.n
        while self.n == n0:
            if time.time() - t > 15 or self.p.poll() is not None: raise RuntimeError(f"camera {self.name!r} not delivering")
            time.sleep(.05)

    def _pump(self, p):
        n = self.w * self.h * 3
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n: return
            self.frame = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
            self.n += 1; self.t_frame = time.time()

    def read(self, max_age=1.0):
        """Newest frame; if the stream has stalled for > max_age s (seen: avfoundation freezes mid-run), restart it."""
        if time.time() - self.t_frame > max_age:
            print("[camera] stream stalled, restarting ffmpeg", flush=True); self._start()
        return True, self.frame.copy()

    def fresh(self, after=0.15):
        """A frame captured at least `after` s from now (motion has stopped; skips buffered frames)."""
        t = time.time() + after
        while self.t_frame < t: time.sleep(.01); self.read()
        return self.frame.copy()

    def isOpened(self): return self.p.poll() is None
    def set(self, *_): return True
    def release(self):
        if self.p and self.p.poll() is None: self.p.kill(); self.p.wait()


pp.open_camera = lambda source, w, h: FFmpegCam(CAMERA, w, h)


def config():
    return json.loads((HW1 / "pick_place_config.json").read_text())


def look():
    c = config(); h = json.loads((HW1 / c["handeye_json"]).read_text())
    fk = URDFFK(HW1 / c["urdf"], offsets=h.get("joint_offsets_deg"))
    import argparse
    robot = pp.robot_reader(argparse.Namespace(port=c["port"], robot_id=c["robot_id"], calibration_dir=None, disable_torque=False))
    cam = FFmpegCam()
    try:
        q, grip = pp.read_q(robot, fk.names)
        _, frame = cam.read()
        out = RUNS / datetime.now().strftime("look_%H%M%S"); out.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "frame.png"), frame)
        result = {"joints_deg": dict(zip(fk.names, np.round(q, 1).tolist())), "gripper": round(grip, 1), "cubes": {}, "tray": None}
        for color in COLORS:
            cc = dict(c, pick_only=False, cube=dict(c["cube"], color=color))
            found, view = pp.Scene(cc, fk).detect(frame, q)
            if "cube" in found:
                T = np.array(found["cube"]["T_base_object"])
                result["cubes"][color] = {"xyz_m": T[:3, 3].round(4).tolist(), "yaw_deg": round(float(np.degrees(pp.cube_yaw(T))), 1),
                                          "pixel": np.round(found["cube"]["pixel"]).tolist()}
                cv2.imwrite(str(out / f"det_{color}.png"), view)
            if "plate" in found and result["tray"] is None:
                result["tray"] = {"xyz_m": np.array(found["plate"]["T_base_object"])[:3, 3].round(4).tolist()}
        pp.save_json(out / "look.json", result)
        print(json.dumps(result, indent=1)); print("saved", out)
        return result
    finally:
        cam.release(); robot.bus.disconnect(disable_torque=False)


def run_hw1(color, pick_only):
    """HW1 pick_place.main() with the color swapped in a temp config copy, output under runs/."""
    assert color in COLOR_HSV_RANGES, f"color must be one of {list(COLOR_HSV_RANGES)}"
    c = config(); c["cube"]["color"] = color
    out = RUNS / datetime.now().strftime(f"{'pick' if pick_only else 'place'}_{color}_%H%M%S"); out.mkdir(parents=True, exist_ok=True)
    cfg = out / "config.json"; cfg.write_text(json.dumps(c, indent=1))
    sys.argv = ["pick_place.py", "--config", str(cfg), "--output", str(out), "--execute", "--auto"] + (["--pick-only"] if pick_only else [])
    try:
        pp.main()
    finally:
        log = json.loads((out / "execution.json").read_text()) if (out / "execution.json").exists() else {"status": "no_execution"}
        print(json.dumps({"status": log.get("status"), "reason": log.get("reason"), "stages": [e["stage"] for e in log.get("events", [])],
                          "output": str(out)}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "look": look()
    elif cmd in ("pick", "place"): run_hw1(sys.argv[2], pick_only=cmd == "pick")
    else: print(__doc__)
