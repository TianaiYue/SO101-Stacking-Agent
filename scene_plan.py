"""Scene reasoning for cube stacking (pure geometry, no robot): what is on top of what, which grasp yaw keeps both
jaws clear of the neighbours, what to push if none does, where the stack goes and in which order.

Scene: {colour: (xy[2], yaw, level)} in the robot base frame (metres, radians), level 0 = on the table.
"""
import numpy as np

SIDE = 0.028          # cube edge (m)
JAW_T = 0.010         # jaw thickness along the closing axis
JAW_W = 0.022         # jaw width across it
OPEN_GAP = 0.060      # inner gap at GRIP_OPEN=20 (CAD, jaw angle from raw ticks; image fit said 81 mm)
FIXED_CLEAR = 0.008   # fixed-jaw inner face to cube face when aligned (stack.CUBE_IN_JAW)
MARGIN = 0.004        # required jaw-to-neighbour clearance
SWEET = np.array([0.22, -0.05])               # best-reachability spot (near-vertical approach)
REACH = (0.16, 0.31)                          # radial band where top-down grasps are comfortable
BASE_BAND = (0.15, 0.24)                      # tower base must be inside: placing on a base at 0.26-0.28 m landed 34-38 mm
                                              # too far out, twice (12-10); at 0.18-0.23 m it held. 4-high IK solves 0.16-0.36
                                              # relocation costs a whole pick+place, so only for clearly far bases)


def rect(c, u, half_u, half_v):
    """Corners of a rectangle centred at c, axis u (unit), half sizes along u and its normal."""
    v = np.array([-u[1], u[0]])
    return np.array([c + su * half_u * u + sv * half_v * v for su, sv in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


def square(xy, yaw):
    return rect(np.asarray(xy, float), np.array([np.cos(yaw), np.sin(yaw)]), SIDE / 2, SIDE / 2)


def jaws(xy, yaw):
    """Footprints of the fixed and the (open) moving jaw when grasping a cube at xy, closing axis at `yaw`
    pointing from the fixed jaw towards the moving jaw."""
    u = np.array([np.cos(yaw), np.sin(yaw)]); xy = np.asarray(xy, float)
    f_in = xy - u * (SIDE / 2 + FIXED_CLEAR)                # fixed jaw inner face
    m_in = f_in + u * OPEN_GAP                              # moving jaw inner face (open)
    return [rect(f_in - u * JAW_T / 2, u, JAW_T / 2, JAW_W / 2), rect(m_in + u * JAW_T / 2, u, JAW_T / 2, JAW_W / 2)]


def _inside(p, poly):
    e = [(poly[(i + 1) % 4] - poly[i], p - poly[i]) for i in range(4)]
    s = [a[0] * b[1] - a[1] * b[0] for a, b in e]
    return all(x >= 0 for x in s) or all(x <= 0 for x in s)


def _seg_dist(p, a, b):
    t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0, 1)
    return np.linalg.norm(p - (a + t * (b - a)))


def poly_dist(A, B):
    """Distance between two convex quads (0 if they overlap)."""
    if any(_inside(p, B) for p in A) or any(_inside(p, A) for p in B): return 0.0
    return min(_seg_dist(p, Q[i], Q[(i + 1) % 4]) for P, Q in ((A, B), (B, A)) for p in P for i in range(4))


def on_top_of(scene, c):
    """Colours sitting directly on cube c."""
    xy, _, lvl = scene[c]
    return [k for k, (p, _, l) in scene.items() if l == lvl + 1 and np.linalg.norm(np.asarray(p) - xy) < SIDE]


def grasp_options(scene, c):
    """[(clearance, yaw, nearest_neighbour)] for the 4 face-aligned yaws, best first. Only cubes at the same or a
    higher level can hit the jaws (fingers stay above lower levels)."""
    xy, yaw0, lvl = scene[c]
    others = [(k, square(p, y)) for k, (p, y, l) in scene.items() if k != c and l >= lvl]
    out = []
    for k in range(4):
        yaw = yaw0 + k * np.pi / 2
        js = jaws(xy, yaw)
        d = [(min(poly_dist(j, sq) for j in js), name) for name, sq in others] or [(np.inf, None)]
        clear, who = min(d)
        out.append((clear, yaw, who))
    return sorted(out, key=lambda t: -t[0])


def choose_grasp(scene, c):
    """Best yaw if some grasp clears every neighbour by MARGIN, else (None, colour to push out of the way)."""
    best = grasp_options(scene, c)[0]
    return (best[1], None) if best[0] >= MARGIN else (None, best[2])


PLATE_R = 0.05                                   # a cube centre this close to the plate centre counts as in it
                                                 # ponytail: radius, not the plate rectangle (detected size is noisy, 74-128 mm)


def in_plate(xy, plate):
    return np.linalg.norm(np.asarray(xy) - np.asarray(plate[0])) < PLATE_R


def push_move(scene, target, neighbour, dist=0.03):
    """Straight push of `neighbour` away from `target`: start behind it, end `dist` further out (base-frame xy)."""
    t, n = np.asarray(scene[target][0]), np.asarray(scene[neighbour][0])
    u = (n - t) / max(np.linalg.norm(n - t), 1e-6)
    return n - u * (SIDE / 2 + JAW_T + 0.006), n + u * dist


def free_spot(scene, avoid=0.06, band=REACH):
    """Reachable table spot (radius in `band`) at least `avoid` from every cube centre, as close to SWEET as possible."""
    best = None
    for r in np.linspace(*band, 8):
        for a in np.radians(np.linspace(-60, 30, 19)):
            p = np.array([r * np.cos(a), r * np.sin(a)])
            if all(np.linalg.norm(p - np.asarray(v[0])) >= avoid for v in scene.values()):
                d = np.linalg.norm(p - SWEET)
                if best is None or d < best[0]: best = (d, p)
    return None if best is None else best[1]


def plan_stack(scene, n=4, wanted=None):
    """High-level action list to build an n-high stack. Re-plan after every action with fresh perception.
    Base: an unblocked table cube nearest SWEET (an existing partial stack on it counts). Then repeatedly move the
    free cube nearest the stack onto it; a cube blocking a needed cube is simply the next one moved."""
    pool = [k for k in scene if wanted is None or k in wanted]
    base = min((k for k in pool if scene[k][2] == 0), key=lambda k: np.linalg.norm(np.asarray(scene[k][0]) - SWEET))
    tower = [base]
    while on_top_of(scene, tower[-1]):
        tower.append(on_top_of(scene, tower[-1])[0])
    actions, s = [], {k: tuple(v) for k, v in scene.items()}
    while len(tower) < n:
        free = [k for k in pool if k not in tower and not on_top_of(s, k)]
        if not free: break
        nxt = min(free, key=lambda k: np.linalg.norm(np.asarray(s[k][0]) - np.asarray(s[base][0])))
        actions.append(("move_onto", nxt, tower[-1]))
        s[nxt] = (s[base][0], s[base][1], len(tower)); tower.append(nxt)
    return base, tower, actions


def plan_order(scene, order, relocate=True):
    """Actions to build exactly `order` (bottom -> top). Keeps an already-correct prefix of the tower, moves anything
    sitting on a cube we still need (or on the tower top, if wrong) to a free table spot first."""
    s = {k: tuple(v) for k, v in scene.items()}
    missing = [c for c in order if c not in s]
    if missing: return None, [("search", missing)]
    def above(c):                                   # whole column on top of c, top first
        col, cur = [], c
        while on_top_of(s, cur): cur = on_top_of(s, cur)[0]; col.append(cur)
        return col[::-1]
    # longest correct prefix: order[0] on the table, order[i] directly on order[i-1]
    done = 1 if s[order[0]][2] == 0 else 0
    while 0 < done < len(order) and on_top_of(s, order[done - 1]) == [order[done]]: done += 1
    if done == 0: return None, [("move_to_table", order[0], free_spot(s))]
    r = np.linalg.norm(np.asarray(s[order[0]][0]))
    if relocate and done == 1 and not above(order[0]) and not BASE_BAND[0] <= r <= BASE_BAND[1]:   # droop grows with reach,
        spot = free_spot(s, band=(REACH[0], BASE_BAND[1])); spot = free_spot(s) if spot is None else spot
        return None, [("move_to_table", order[0], spot)]                         # so build the tower near SWEET
    actions = []
    for blocker in above(order[done - 1]):          # wrong cubes on the current tower top
        actions.append(("move_to_table", blocker, None))
    if actions: return order[:done], actions
    if done == len(order): return list(order), []   # complete, nothing extra on top
    nxt = order[done]
    blockers = above(nxt)
    if blockers: return order[:done], [("move_to_table", blockers[0], None)]
    return order[:done], [("move_onto", nxt, order[done - 1])]


if __name__ == "__main__":
    # self-check on the cluttered scene seen at 12:15 (yellow sitting on green)
    sc = {"orange": ([.327, -.042], 0, 0), "blue": ([.255, -.022], 0, 0), "green": ([.257, -.058], 0, 0),
          "purple": ([.229, -.119], 0, 0), "yellow": ([.246, -.074], 0, 1), "red": ([.17, .04], 0, 0)}
    assert on_top_of(sc, "green") == ["yellow"]
    base, tower, acts = plan_stack(sc)
    print("base", base, "tower", tower, "actions", acts)
    assert tower[:2] == ["green", "yellow"] and len(tower) == 4, "partial stack yellow-on-green must be reused"
    for c in ("blue", "purple", "red"):
        print(c, [(round(cl * 1000, 1), round(float(np.degrees(y))), w) for cl, y, w in grasp_options(sc, c)])
    # a cube boxed in on both sides along both axes -> no clear yaw -> push the nearest neighbour
    boxed = {"t": ([.22, 0], 0, 0), "a": ([.22 + .04, 0], 0, 0), "b": ([.22 - .04, 0], 0, 0),
             "c": ([.22, .04], 0, 0), "d": ([.22, -.04], 0, 0)}
    yaw, push = choose_grasp(boxed, "t"); assert yaw is None and push in "abcd"
    print("boxed: push", push, np.round(push_move(boxed, "t", push), 3).tolist())
    print("free spot", np.round(free_spot(sc), 3))
    # explicit order: green is the base and already carries yellow -> next is blue onto yellow
    done, acts = plan_order(sc, ["green", "yellow", "blue", "red"]); print("order g-y-b-r:", done, acts)
    assert done == ["green", "yellow"] and acts == [("move_onto", "blue", "yellow")]
    # yellow must not stay on green if the order starts green-red: take yellow off first
    done, acts = plan_order(sc, ["green", "red", "blue", "purple"]); print("order g-r-b-p:", done, acts)
    assert acts[0][:2] == ("move_to_table", "yellow")
    # complete tower -> nothing to do; an extra cube on top of it -> take it off
    full = {"a": ([.22, 0], 0, 0), "b": ([.22, 0], 0, 1), "c": ([.22, 0], 0, 2), "d": ([.22, 0], 0, 3)}
    assert plan_order(full, ["a", "b", "c", "d"]) == (["a", "b", "c", "d"], [])
    far = dict(sc, red=([.35, -.12], 0, 0))                                   # base out of the comfortable band
    assert plan_order(far, ["red", "blue", "purple", "orange"])[1][0][:2] == ("move_to_table", "red")
    assert plan_order(far, ["red", "blue", "purple", "orange"], relocate=False)[1][0][0] != "move_to_table"   # base in the plate stays
    assert plan_order(full, ["a", "b", "c"])[1][0][:2] == ("move_to_table", "d")
    plate = ([.15, .20], 0.0); assert in_plate([.17, .22], plate) and not in_plate([.30, 0], plate)
    # a cube we need that is buried: its blocker moves first
    done, acts = plan_order(sc, ["red", "green", "blue", "purple"]); print("order r-g-b-p:", done, acts)
    assert acts[0][:2] == ("move_to_table", "yellow")
