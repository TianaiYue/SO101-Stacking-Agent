"""Real SO101 follower on the Mac, in the same joint convention as sim.py (radians, so101_new_calib zero = mid-range).
Run with the lerobot conda env: /opt/miniconda3/envs/lerobot/bin/python
"""
import subprocess, time, numpy as np
from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig

PORT = "/dev/tty.usbmodem5B421342761"
CAL_ID = "my_awesome_follower_arm"
CAMERA = "Innomaker-U20CAM-1080p-S1"  # open by NAME: avfoundation indices drift (index 1 once opened the FaceTime cam)
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
# ponytail: calibration knobs. SIGN maps lerobot degrees -> sim radians per joint (verified by moving each joint);
# gripper: lerobot 0..100 (0 = closed) <-> sim rad, linear between the two ends.
SIGN = np.array([1, 1, 1, 1, 1])
GRIP_SIM = (-0.1745, 1.745)
MAX_SPEED = np.deg2rad(30)   # rad/s cap for every interpolated move
RATE = 50                    # Hz command rate


class RealArm:
    def __init__(self):
        self.robot = SOFollower(SOFollowerRobotConfig(port=PORT, id=CAL_ID, use_degrees=True))
        self.bus = self.robot.bus

    def connect(self):
        self.bus.connect()
        # Goal_Position may hold a stale target; torque-on would jump there. Pin it to where the arm is now.
        raw = self.bus.sync_read("Present_Position", normalize=False)
        self.bus.sync_write("Goal_Position", raw, normalize=False)
        self.robot.configure()   # sets PID/limits, re-enables torque -> holds current pose
        return self

    # ---- conversions ----
    @staticmethod
    def to_sim(v):  # dict from lerobot -> sim q[6]
        q = np.deg2rad([v[n] for n in NAMES[:5]]) * SIGN
        g = GRIP_SIM[0] + v["gripper"] / 100 * (GRIP_SIM[1] - GRIP_SIM[0])
        return np.r_[q, g]

    @staticmethod
    def to_real(q):
        d = dict(zip(NAMES[:5], np.rad2deg(np.asarray(q[:5]) * SIGN)))
        d["gripper"] = float(np.clip((q[5] - GRIP_SIM[0]) / (GRIP_SIM[1] - GRIP_SIM[0]) * 100, 0, 100))
        return d

    # ---- io ----
    def q(self):
        return self.to_sim(self.bus.sync_read("Present_Position"))

    def goto(self, q_target, speed=MAX_SPEED):
        """Straight joint-space line from the measured pose to q_target (6 sim rad), speed-capped, then wait to settle."""
        q0, q1 = self.q(), np.asarray(q_target, float)
        n = max(2, int(np.abs(q1 - q0).max() / speed * RATE))
        for a in np.linspace(0, 1, n)[1:]:
            t = time.time()
            self.bus.sync_write("Goal_Position", self.to_real(q0 + a * (q1 - q0)))
            time.sleep(max(0, 1 / RATE - (time.time() - t)))
        time.sleep(0.4)
        return self.q()

    def snapshot(self, path, settle_frames=15):
        p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "avfoundation", "-pixel_format", "uyvy422",
                            "-framerate", "30", "-video_size", "1920x1080", "-i", CAMERA,
                            "-vf", f"select=eq(n\\,{settle_frames})", "-frames:v", "1", "-y", path], timeout=30)
        assert p.returncode == 0, "camera capture failed"
        return path

    def disconnect(self, keep_torque=True):
        """keep_torque=True leaves the arm holding its pose; False lets it go limp (only do that at the rest pose)."""
        if not keep_torque: self.bus.disable_torque()
        self.bus.disconnect(disable_torque=False)
