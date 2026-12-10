"""SO101 grasp test bench in MuJoCo: random tabletop scene, top-down RGB-D camera, IK, grasp execution.

A grasp is (x, y, z, yaw, width) in the world frame (robot base at origin, +x forward, table at z=0):
centre between the jaws, closing direction rotated `yaw` about +z, object width along that direction.
"""
import numpy as np, mujoco

import os
ROBOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_party/SO-ARM100/Simulation/SO101")
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
CAM_POS, CAM_FOVY, W, H = (0.24, 0.0, 0.55), 50.0, 640, 480
HOME = np.array([0, -1.2, 1.2, 1.3, 0])  # tucked, out of the camera view
GRIP_OPEN, GRIP_CLOSED = 1.0, -0.17      # gripper joint (rad); 1.0 ~ 8 cm opening
# ponytail: calibration knobs, measured in sim with a 3 cm cube (see __main__), re-measure for the real arm
JAW_OFFSET = 0.008   # fixed-jaw inner face sits this far behind gripperframe along the closing axis
TIP_DEPTH = 0.015    # how far below the object's top surface the fingertips go
MAX_TILT = np.deg2rad(30)  # allowed deviation from vertical when vertical is unreachable


def scene_xml(objects):
    """objects: list of dicts {type, size, rgba, pos, yaw}"""
    bodies = []
    for i, o in enumerate(objects):
        q = [np.cos(o["yaw"] / 2), 0, 0, np.sin(o["yaw"] / 2)]
        bodies.append(
            f'<body name="obj{i}" pos="{o["pos"][0]} {o["pos"][1]} {o["pos"][2]}" quat="{q[0]} 0 0 {q[3]}">'
            f'<freejoint/><geom type="{o["type"]}" size="{" ".join(map(str, o["size"]))}" '
            f'rgba="{" ".join(map(str, o["rgba"]))}" mass="0.05" friction="1.5 0.01 0.001" condim="6"/></body>')
    return f"""<mujoco>
  <include file="so101_new_calib.xml"/>
  <option timestep="0.002" cone="elliptic" impratio="10" noslip_iterations="5"/>
  <visual><global offwidth="{W}" offheight="{H}"/><headlight ambient=".4 .4 .4" diffuse=".6 .6 .6"/></visual>
  <asset><texture name="tbl" type="2d" builtin="flat" mark="random" random="0.02" rgb1=".75 .72 .68" markrgb=".6 .58 .55" width="512" height="512"/>
         <material name="tbl" texture="tbl" texrepeat="3 3"/></asset>
  <worldbody>
    <light pos="0.3 0 1.2" dir="0 0 -1"/>
    <geom name="table" type="plane" size="1 1 .01" material="tbl" friction="1 0.01 0.001"/>
    <camera name="top" pos="{CAM_POS[0]} {CAM_POS[1]} {CAM_POS[2]}" xyaxes="0 -1 0 1 0 0" fovy="{CAM_FOVY}"/>
    {''.join(bodies)}
  </worldbody>
</mujoco>"""


def random_objects(rng, n=3):
    """Graspable primitives in the reachable band in front of the robot, non-overlapping."""
    palette = {"red": (.85, .15, .15, 1), "green": (.15, .7, .2, 1), "blue": (.15, .3, .85, 1),
               "yellow": (.9, .8, .1, 1), "purple": (.6, .2, .7, 1), "orange": (.95, .5, .1, 1)}
    names = rng.permutation(list(palette))[:n]
    objs, placed = [], []
    for c in names:
        kind = rng.choice(["box", "cube", "cylinder", "bar"])
        if kind == "cube":
            s = rng.uniform(.012, .02); size, typ, h = [s, s, s], "box", s
        elif kind == "box":
            size = [rng.uniform(.012, .02), rng.uniform(.02, .035), rng.uniform(.01, .02)]; typ, h = "box", size[2]
        elif kind == "bar":
            size = [rng.uniform(.01, .014), rng.uniform(.04, .06), rng.uniform(.01, .015)]; typ, h = "box", size[2]
        else:
            size = [rng.uniform(.012, .02), rng.uniform(.015, .03)]; typ, h = "cylinder", size[1]
        for _ in range(100):
            p = np.array([rng.uniform(.17, .30), rng.uniform(-.12, .12)])
            if all(np.linalg.norm(p - q) > .085 for q in placed): break
        placed.append(p)
        objs.append(dict(type=typ, size=[round(float(v), 4) for v in size], rgba=palette[c], pos=[*p.round(4), h + 1e-3],
                         yaw=float(rng.uniform(-np.pi, np.pi)), name=f"{c} {kind if kind != 'box' else 'block'}"))
    return objs


class Bench:
    def __init__(self, objects):
        self.objects = objects
        self.m = self._load(objects)
        self.d = mujoco.MjData(self.m)
        self.arm_q = [self.m.joint(j).qposadr[0] for j in ARM]
        self.arm_dof = [self.m.joint(j).dofadr[0] for j in ARM]
        self.grip_q = self.m.joint("gripper").qposadr[0]
        self.site = self.m.site("gripperframe").id
        self.cam = self.m.camera("top").id
        self.d.qpos[self.arm_q] = HOME; self.d.qpos[self.grip_q] = GRIP_CLOSED
        self.d.ctrl[:5] = HOME; self.d.ctrl[5] = GRIP_CLOSED
        self.step(500)
        self.renderer = mujoco.Renderer(self.m, H, W)

    @staticmethod
    def _load(objects):
        # written inside the robot dir so the <include> and its meshdir="assets" resolve
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".xml", dir=ROBOT_DIR, delete=False) as f:
            f.write(scene_xml(objects)); path = f.name
        try:
            return mujoco.MjModel.from_xml_path(path)
        finally:
            os.remove(path)

    def step(self, n):
        mujoco.mj_step(self.m, self.d, n)

    # ---------- camera ----------
    def render(self):
        r = self.renderer
        r.update_scene(self.d, camera="top"); rgb = r.render().copy()
        r.enable_depth_rendering(); r.update_scene(self.d, camera="top"); depth = r.render().copy(); r.disable_depth_rendering()
        return rgb, depth

    @property
    def K(self):
        f = H / 2 / np.tan(np.deg2rad(CAM_FOVY) / 2)
        return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])

    def pixel_to_world(self, u, v, depth):
        """pixel (u right, v down) + metric depth -> world xyz. Camera looks straight down, image-right = -y, image-down = -x."""
        K = self.K
        xc, yc = (u - K[0, 2]) * depth / K[0, 0], (v - K[1, 2]) * depth / K[1, 1]
        return np.array([CAM_POS[0] - yc, CAM_POS[1] - xc, CAM_POS[2] - depth])

    def world_to_pixel(self, p):
        K = self.K; depth = CAM_POS[2] - p[2]
        return np.array([K[0, 0] * (CAM_POS[1] - p[1]) / depth + K[0, 2], K[1, 1] * (CAM_POS[0] - p[0]) / depth + K[1, 2]])

    # ---------- IK ----------
    def ik(self, pos, yaw, q0=None, iters=300):
        """Top-down IK: gripperframe at pos, approach (site x) = -z, closing axis (site z) = (cos yaw, sin yaw, 0).
        5 joints can't always hold vertical (wrist_flex hits its limit high up / far out), so retry with a weak
        orientation weight: position stays exact, approach may tilt up to MAX_TILT."""
        q, ok = self._ik(pos, yaw, q0, iters, w_app=.3, min_cos=.97)
        return (q, ok) if ok else self._ik(pos, yaw, q0, iters, w_app=.03, min_cos=np.cos(MAX_TILT))

    def _ik(self, pos, yaw, q0, iters, w_app, min_cos):
        m, d = self.m, mujoco.MjData(self.m)
        d.qpos[:] = self.d.qpos
        d.qpos[self.arm_q] = HOME if q0 is None else q0
        approach, close = np.array([0, 0, -1.]), np.array([np.cos(yaw), np.sin(yaw), 0])
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        lo, hi = m.jnt_range[[m.joint(j).id for j in ARM]].T
        for _ in range(iters):
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            R = d.site_xmat[self.site].reshape(3, 3)
            err = np.r_[pos - d.site_xpos[self.site], w_app * np.cross(R[:, 0], approach), .1 * np.cross(R[:, 2], close)]
            if np.linalg.norm(err[:3]) < 1e-3 and np.linalg.norm(err[3:]) < 5e-3: break
            mujoco.mj_jacSite(m, d, jp, jr, self.site)
            J = np.r_[jp, w_app * jr, .1 * jr][:, self.arm_dof]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(9), err)
            d.qpos[self.arm_q] = np.clip(d.qpos[self.arm_q] + dq, lo, hi)
        mujoco.mj_kinematics(m, d)
        R = d.site_xmat[self.site].reshape(3, 3)
        ok = np.linalg.norm(pos - d.site_xpos[self.site]) < 4e-3 and -R[2, 0] > min_cos
        return d.qpos[self.arm_q].copy(), ok

    def move(self, q, grip, t=1.0):
        """Linear joint-space interpolation of the position targets, then settle."""
        q0, g0 = self.d.ctrl[:5].copy(), self.d.ctrl[5]
        n = int(t / self.m.opt.timestep / 10)
        for a in np.linspace(0, 1, n):
            self.d.ctrl[:5] = q0 + a * (q - q0); self.d.ctrl[5] = g0 + a * (grip - g0); self.step(10)
        self.step(150)

    # ---------- grasp ----------
    def execute(self, x, y, z, yaw, width=0.04):
        """Returns (lifted_object_index or None, info). The fixed jaw is at gripperframe; the moving jaw swings
        towards it, so the frame goes to the side of the object, half a width + jaw offset behind the centre."""
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2          # grasp is symmetric: keep wrist_roll small
        close = np.array([np.cos(yaw), np.sin(yaw), 0])
        p = np.array([x, y, max(z, 0.012)]) - (width / 2 + JAW_OFFSET) * close
        z0 = [self.d.xpos[self.m.body(f"obj{i}").id][2] for i in range(len(self.objects))]
        q_pre, ok1 = self.ik(p + [0, 0, .05], yaw)
        q_grasp, ok2 = self.ik(p, yaw, q_pre)
        if not (ok1 and ok2): return None, "ik_fail"
        self.move(q_pre, GRIP_OPEN, 1.5)
        self.move(q_grasp, GRIP_OPEN, 1.0)
        self.move(q_grasp, GRIP_CLOSED, 0.8)
        q_up, _ = self.ik(p + [0, 0, .06], yaw, q_grasp)
        self.move(q_up, GRIP_CLOSED, 1.2)
        self.step(500)
        lifted = [i for i in range(len(self.objects)) if self.d.xpos[self.m.body(f"obj{i}").id][2] > z0[i] + .035]
        return (lifted[0] if lifted else None), ("ok" if lifted else "dropped_or_missed")

    def object_pose(self, i):
        b = self.m.body(f"obj{i}").id
        R = self.d.xmat[b].reshape(3, 3)
        return self.d.xpos[b].copy(), np.arctan2(R[1, 0], R[0, 0])


def oracle_grasp(bench, i):
    """Ground-truth grasp for object i: across its short side."""
    o = bench.objects[i]; pos, yaw = bench.object_pose(i)
    if o["type"] == "cylinder": return pos[0], pos[1], 2 * pos[2] - TIP_DEPTH, 0.0, 2 * o["size"][0]
    sx, sy = o["size"][:2]
    g_yaw, w = (yaw, 2 * sx) if sx <= sy else (yaw + np.pi / 2, 2 * sy)
    return pos[0], pos[1], 2 * pos[2] - TIP_DEPTH, g_yaw, w


if __name__ == "__main__":
    # self-check: oracle grasps on random scenes must mostly succeed, else IK/execution/knobs are broken
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    rng, hits, fails = np.random.default_rng(0), 0, []
    for k in range(n):
        objs = random_objects(rng, 3)
        b = Bench(objs)
        got, info = b.execute(*oracle_grasp(b, 0))
        hits += got == 0
        if got != 0: fails.append((k, objs[0]["name"], objs[0]["size"], info))
    print(f"oracle success {hits}/{n}"); [print("  fail", f) for f in fails]
    assert hits >= 0.8 * n, "oracle grasps should succeed; check IK / JAW_OFFSET / gripper collision"
