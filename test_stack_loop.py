"""Offline check of stack.stack(): fake arm, real planner. Run: .venv/bin/python test_stack_loop.py"""
import numpy as np
import stack as S


class FakeArm:
    def __init__(self, scene, miss=(), misplace=(), bump=(), crooked=()):
        self.world = {k: (np.array(v[0], float), v[1], v[2]) for k, v in scene.items()}
        self.miss, self.misplace, self.bump, self.log, self.looks = list(miss), list(misplace), list(bump), [], 0
        self.held, self.crooked = None, list(crooked)

    def mark(self, w): self.log.append(w)
    def pause(self, w): pass
    def R_yaw(self): return 0.0
    def remember_tower(self, *a): pass
    def tower_memory(self, scene): return scene
    def check_advice(self, c, new, seen): return "relook"   # rules-only behaviour (AGENT off)
    def move(self, *a, **k): pass
    def overview(self): self.looks += 1; return dict(self.world)
    def search(self, wanted): return self.overview()

    def pick(self, c, xy, yaw, lvl, top=0.0, exact=False):
        if c in self.miss: self.miss.remove(c); return None
        if c in self.bump: self.bump.remove(c); raise RuntimeError("tracking error >15 deg (collision?)")
        self.held = c; return yaw

    def place(self, onto, lvl, xy, yaw):
        c, self.held = self.held, None
        off = np.array([.03, 0]) if c in self.misplace else 0          # lands 3 cm off -> place check must catch it
        if c in self.misplace: self.misplace.remove(c)
        if c in self.crooked: self.crooked.remove(c); off = np.array([.008, 0])   # 8 mm off -> re-seat in place
        self.world[c] = (self.world[onto][0] + off, yaw, lvl + 1)

    def place_table(self, xy, yaw):
        c, self.held = self.held, None; self.world[c] = (np.asarray(xy, float), yaw, 0)

    def push(self, a, b, lvl): pass
    def recover(self): self.held = None
    def look_at(self, c, lvl, xy, yaw): self.pins = getattr(self, "pins", 0) + 1; return self.locate(c, lvl, xy)

    def locate(self, c, lvl, xy, strict=False, max_d=.06):
        p, y, l = self.world[c]
        return (p, y) if l == lvl else None


def demo():
    scene = {"orange": ([.327, -.042], 0, 0), "blue": ([.255, -.022], 0, 0), "green": ([.257, -.058], 0, 0),
             "purple": ([.229, -.119], 0, 0), "yellow": ([.246, -.074], 0, 1), "red": ([.17, .04], 0, 0)}
    order = ["red", "green", "blue", "purple"]                        # yellow sits on green: must be moved off first

    a = FakeArm(scene); S.stack(a, order)
    assert a.log[-2] == "DONE", a.log
    w = a.world
    for i in range(1, 4):
        assert w[order[i]][2] == i and np.linalg.norm(w[order[i]][0] - w["red"][0]) < 1e-9, (order[i], w[order[i]])
    assert w["yellow"][2] == 0, "yellow must have been taken off green"
    assert a.looks == 1, f"no miss/failed check -> one overview only, got {a.looks}"
    assert a.pins == 1, f"only the base needs an empty-handed pin (later tops come from the place check), got {a.pins}"

    b = FakeArm(scene, miss=["blue"], misplace=["green"]); S.stack(b, order)
    assert b.log[-2] == "DONE", b.log
    assert b.looks == 3, f"a miss and a failed place check each cost one re-look, got {b.looks}"
    c = FakeArm(scene, bump=["green"]); S.stack(c, order)
    assert c.log[-2] == "DONE" and any("action failed" in w for w in c.log) and c.looks == 2, c.log
    m = S.Arm.__new__(S.Arm); m.state = {"tower": {"colors": ["red", "yellow"], "xy": [.22, .07]}}
    seen = {"yellow": (np.array([.20, .06]), .1, 0), "blue": (np.array([.3, 0]), 0, 0)}
    got = m.tower_memory(seen)
    assert got["red"][2] == 0 and got["yellow"][2] == 1 and np.allclose(got["red"][0], [.22, .07]), got
    assert "red" not in m.tower_memory({"yellow": (np.array([.30, .0]), 0, 0)}), "top moved away -> memory not used"
    m.state["tower"] = {"colors": ["red", "yellow", "blue"], "xy": [.22, .07]}       # yellow misread as a loose cube
    got = m.tower_memory({"blue": (np.array([.21, .06]), 0, 1), "yellow": (np.array([.26, .09]), 0, 0)})
    assert [got[c][2] for c in ("red", "yellow", "blue")] == [0, 1, 2], got
    m.state["tower"] = {"colors": ["red", "purple"], "xy": [.287, .016]}          # purple fell off, both visible
    got = m.tower_memory({"red": (np.array([.274, .016]), 0, 0), "purple": (np.array([.321, .019]), 0, 0)})
    assert got["purple"][2] == 0 and np.allclose(got["purple"][0], [.321, .019]), got
    print("ok:", len(a.log), "log lines;", a.looks, "/", b.looks, "/", c.looks,
          "overviews (clean / miss+misplace / bump)")


if __name__ == "__main__":
    demo()
