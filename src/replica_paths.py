"""Test of 5 simple camera-path options on a few Replica scenes (videos + coverage numbers for the user to pick one).

  python replica_paths.py run [scene ...]     render every option for the scenes (default: TEST); needs envs/habitat (+ LD_LIBRARY_PATH)
  python replica_paths.py page                videos (mp4), maps and stats -> $FLOWGRAPH_DATA/replica/paths_test/page/

Shared camera: head height 1.5 m + 3 cm bob, 0.5 m/s (0.3x while turning > 45 deg), turns <= 30 deg/s, pitch -12 +- 6 deg,
one frame / 0.5 s, 640x480, hfov 60. Nothing looks at the labels. RGB from the real textures (replica_ptex), labels ray-cast.
Options:
  explore          2 m floor cells; walk (shortest path) to the nearest unvisited cell; a cell is visited once the camera passes within
                   0.75 m; at each reached cell pause and look left 60 / right 60 / back (8 s). While walking: gentle sway +-30 deg.
  explore_nopause  same route, no pauses, sway +-45 deg.
  edges            loop through 1 m cells (visited within 0.4 m) of floor in the 30-65th percentile of distance to obstacles (a strip
                   along walls and furniture), nearest unvisited first, looking 45 deg away
                   from the nearest wall/furniture (toward the room), no pauses.
  tour360          explore's route without the small pauses; at a few spread stops (1 per ~10 m2, 2-8) a slow full turn (12 s).
  wander           random spots >= 2 m apart, same pauses and sway as explore; same duration as explore in that scene.
"""
import json, os, sys, subprocess
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).parent))
import replica_data as rd

OUT = rd.R / "paths_test"
OLD = ["explore", "explore_nopause", "edges", "tour360", "wander"]          # round 1 (2026-12-21)
NEW = ["edges_ahead", "edges_centre", "edges_open", "edges_wide", "edges_ahead_guard", "edges_centre_ahead_guard",
       "edges_centre_ahead_guard_wide", "explore_open_guard_wide"]          # round 2: gaze rules against wall staring
CUR = ["curious", "curious_wide"]                                           # round 3: look at things, walk to new things
WIDE_HFOV, AHEAD, GUARD_M = 90.0, 2.5, 1.2
MIN_T = 60.0                                                                # curious2: keep walking (revisits) until at least 60 s
# round 4: shortest route that sees ~all objects (set cover + shortest order + pruning), with variations of "look where it's open"
R4 = {  # name: (route, gaze rules, search span deg, look-ahead m, wide lens)
    "c90_og":       ("cover90", {"open", "guard"}, 90, 1.0, False),
    "c100_og":      ("cover100", {"open", "guard"}, 90, 1.0, False),
    "c90p_og":      ("cover90p", {"open", "guard"}, 90, 1.0, False),
    "c90p_o":       ("cover90p", {"open"}, 90, 1.0, False),
    "c90p_og120":   ("cover90p", {"open", "guard"}, 120, 1.0, False),
    "c90p_oga":     ("cover90p", {"open", "guard"}, 90, AHEAD, False),
    "c90p_ogt":     ("cover90p", {"open", "guard", "targets"}, 90, 1.0, False),
    "c90p_og_wide": ("cover90p", {"open", "guard"}, 90, 1.0, True),
    "curious2":     ("curious2", set(), 0, 0, False)}
OPTS = OLD + NEW + CUR + list(R4)
TEST = ["room_0", "office_3", "apartment_0"]
STRUCT = {"wall", "floor", "ceiling", "undefined", "door", "window", "beam", "pillar", "vent", "blinds", "rug", "mat", ""}
CELL, VISIT_R, LOOK, MAX_FRAMES, MIN_PX, GAP = 2.0, 0.75, 60.0, 720, 1500, 9   # GAP frames between sightings = away >= 4 s
DT, SPEED, TURN, HEIGHT = rd.DT, rd.SPEED, rd.TURN, rd.HEIGHT


def wrap(a): return (a + 180) % 360 - 180
def yaw_of(v): return float(np.degrees(np.arctan2(-v[0], -v[2])))          # nav frame, yaw 0 looks along -z (as replica_data.walk)


def navmesh(scene):
    import habitat_sim
    pf = habitat_sim.PathFinder(); pf.load_nav_mesh(str(rd.RAW / scene / "habitat/mesh_semantic.navmesh")); assert pf.is_loaded
    pf.seed(rd.SCENES.index(scene))                                     # random navigable points are reproducible
    return pf


def geo(pf, a, b):
    import habitat_sim
    sp = habitat_sim.ShortestPath(); sp.requested_start = a; sp.requested_end = b
    return (sp.geodesic_distance, np.array(sp.points)) if pf.find_path(sp) and np.isfinite(sp.geodesic_distance) else (np.inf, None)


def cells(P, size, ok):
    """One point per floor cell (size m): the allowed point nearest the middle of the cell's allowed points."""
    P = P[ok]; key = np.floor(P[:, [0, 2]] / size).astype(int); out = []
    for k in np.unique(key, axis=0):
        Q = P[(key == k).all(1)]; out.append(Q[np.argmin(np.linalg.norm(Q - Q.mean(0), axis=1))])
    return np.array(out)


def tour(pf, T, rng, vr=VISIT_R):
    """Nearest-unvisited-first walk over targets T. -> polyline, arc length at each reached target, order of reached targets."""
    vis = np.zeros(len(T), bool); cur = T[rng.integers(len(T))]; pts = [cur[None]]; L = 0.0; arrive, order = [], []
    def mark(Q): vis[np.min(np.linalg.norm((T[:, None] - Q[None])[..., [0, 2]], axis=2), 1) < vr] = True
    mark(cur[None])
    while not vis.all():
        cand = np.where(~vis)[0]; ds = [geo(pf, cur, T[j]) for j in cand]
        j = int(np.argmin([d for d, _ in ds])); d, seg = ds[j]
        if not np.isfinite(d): break                                     # rest unreachable
        pts.append(seg[1:]); L += d; mark(seg); vis[cand[j]] = True; cur = T[cand[j]]; arrive.append(L); order.append(cand[j])
    return np.concatenate(pts), arrive, order


def smooth_line(x, k=9):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]; q = np.arange(0, s[-1], 0.05)
    x = np.stack([np.interp(q, s, x[:, i]) for i in range(3)], 1)
    pad = np.pad(x, ((k // 2, k // 2), (0, 0)), mode="edge"); ker = np.ones(k) / k
    return np.stack([np.convolve(pad[:, i], ker, "valid") for i in range(3)], 1)


def move(line, stops, offset, rng, ahead=1.0):
    """Walk along line; stops = [(arc length, 'look'|'spin')]; offset(t, p, heading) = head turn while walking."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    def at(d): return np.array([np.interp(d, s, line[:, i]) for i in range(3)])
    def heading(d):
        v = at(min(d + ahead, s[-1])) - at(d); return None if np.hypot(v[0], v[2]) < 1e-3 else yaw_of(v)
    ph = rng.uniform(0, 2 * np.pi); stops = sorted(stops, key=lambda x: x[0]); d = t = 0.0; yaw = heading(0.0) or 0.0; out = []; sub = 10; dt = DT / sub
    pause = None                                                         # list of remaining yaw targets (absolute) while standing
    while d < s[-1] - 1e-3 and len(out) < MAX_FRAMES:
        for _ in range(sub):
            if pause is None and stops and d >= stops[0][0]:
                kind = stops.pop(0)[1]; sg = rng.choice([-1, 1])
                if callable(kind): pause = kind(yaw)                     # sweep: absolute yaw targets from the arrival yaw
                else: pause = [yaw + sg * LOOK, yaw - sg * LOOK, yaw] if kind == "look" else [yaw + sg * 120, yaw + sg * 240, yaw + sg * 360]
            if pause:
                err = pause[0] - yaw; yaw += np.clip(err, -TURN * dt, TURN * dt)
                if abs(err) < 1e-3: pause.pop(0)
                if not pause: pause = None
            else:
                h = heading(d); h = yaw if h is None else h
                offset.yaw = yaw                                         # lets a gaze rule know where the camera actually looks
                err = wrap(h + offset(t, at(d), h) - yaw); yaw += np.clip(err, -TURN * dt, TURN * dt)
                d = min(d + SPEED * dt * (0.3 if abs(err) > 45 else 1.0), s[-1])
            t += dt
        p = at(d); p[1] += HEIGHT + (0.03 * np.sin(2 * np.pi * t / 1.1) if pause is None else 0.0)   # no bob while standing
        out.append(dict(t=round(t, 3), pos=p.tolist(), yaw=float(yaw), pitch=float(-12 + 6 * np.sin(2 * np.pi * t / 13.0 + ph))))
    return out


def sway(amp, rng):
    a, b = rng.uniform(0, 2 * np.pi, 2)
    return lambda t, p, h: amp * (0.65 * np.sin(2 * np.pi * t / 9.0 + a) + 0.35 * np.sin(2 * np.pi * t / 3.7 + b))


def fan(sc, p, yaws, hfov, n=5, cap=6.0):
    """Horizontal free distance (m, eye level, capped) for each yaw: median over n rays across the field of view."""
    import open3d as o3d
    yaws = np.asarray(yaws, float); off = np.linspace(-hfov / 2, hfov / 2, n); a = np.radians(yaws[:, None] + off[None]).ravel()
    d = np.stack([-np.sin(a), np.zeros_like(a), -np.cos(a)], 1)              # nav frame (yaw 0 looks -z)
    d = np.stack([d[:, 0], -d[:, 2], d[:, 1]], 1)                           # -> raw z-up frame
    o = np.broadcast_to(np.array([p[0], -p[2], p[1] + HEIGHT], np.float32), d.shape)
    th = sc.cast_rays(o3d.core.Tensor(np.concatenate([o, d], 1).astype(np.float32)))["t_hit"].numpy()
    return np.median(np.minimum(np.nan_to_num(th, posinf=cap), cap).reshape(len(yaws), n), 1)


def gaze(sc, rules, hfov, rng, span=90, look=None):
    """Head rule from geometry only (no labels). rules: subset of {centre, open, guard}; returns offset(t, p, heading) for move().
    centre: look toward the middle of the free space visible around the camera (24 rays, 360 deg) = into the room.
    open:   look toward the direction (heading +-90, 15 deg steps) with the most free distance; switch only if 25% better.
    guard:  if the chosen direction has a wall/furniture closer than 1.2 m, take the most open direction within +-120 of it."""
    sw = sway(10, rng); st = dict(t=-1.0, tgt=None); seen = set()
    def f(t, p, h): return g(t, p, h)
    ring = np.arange(0, 360, 15.0)
    def g(t, p, h):
        if look is not None and hasattr(f, "yaw") and t - st.get("ts", -1) >= DT:      # targets: remember what was actually seen
            seen.update(i for i, n in look(p + [0, HEIGHT, 0], f.yaw, -12)[0].items() if n >= look.need); st["ts"] = t
        if t - st["t"] >= 0.25 or st["tgt"] is None:
            tgt = h
            if "centre" in rules:
                a = np.radians(ring); r = fan(sc, p, ring, 1.0, n=1)
                c = np.array([np.mean(-np.sin(a) * r), np.mean(-np.cos(a) * r)])
                if np.hypot(*c) > 0.3: tgt = h + np.clip(wrap(yaw_of(np.array([c[0], 0, c[1]])) - h), -100, 100)
            if "open" in rules:
                cand = h + np.arange(-span, span + 1, 15.0); sc_ = fan(sc, p, cand, hfov)
                if "targets" in rules:                                   # + lean toward objects not yet seen (labels)
                    sc_ = sc_ + 1.5 * np.array([sum(min(n / (3 * look.need), 1.0) for i, n in look(p + [0, HEIGHT, 0], y, -12)[0].items() if i not in seen)
                                                 for y in cand])
                best = cand[int(np.argmax(sc_))]; prev = st.get("open")
                if prev is not None and abs(wrap(prev - h)) <= span:
                    k = int(np.argmin(np.abs(wrap(cand - prev))))
                    if sc_[k] * 1.25 >= sc_.max(): best = prev
                st["open"] = best; tgt = best
            if "guard" in rules and fan(sc, p, [tgt], hfov)[0] < GUARD_M:
                cand = tgt + np.arange(-120, 121, 15.0); tgt = cand[int(np.argmax(fan(sc, p, cand, hfov)))]
            prev = st["tgt"]; st["tgt"] = tgt if prev is None else prev + 0.6 * wrap(tgt - prev); st["t"] = t
        return wrap(st["tgt"] - h) + sw(t, p, h)
    return f


def make_look(scene, sc, tri, w=48, h=36):
    """look(p, yaw, pitch) -> ({object: rays}, wall share, close share) from a small label render; look.need = rays for ~1500 px."""
    cl = rd.classes(scene); thing = np.zeros(max(cl) + 2, bool)
    for i, c in cl.items(): thing[i] = c not in STRUCT
    def look(p, yaw, pitch):
        ids, dep = rd.cast(sc, tri, p, yaw, pitch, w, h); ids = ids.ravel(); ok = ids >= 0
        u, c = np.unique(ids[ok], return_counts=True); m = thing[u]
        return dict(zip(u[m].tolist(), c[m].tolist())), 1 - c[m].sum() / (w * h), (np.mean(dep[dep > 0] < 0.6) if (dep > 0).any() else 1.0)
    look.need = MIN_PX / (rd.W * rd.H) * w * h
    return look


def view_bins(look, q, cache=None):
    """Objects seen (>= ~1500 px) looking at yaw 0, 45, ..., 315 from floor point q (eye height, pitch -12). Cached on a 0.25 m grid."""
    key = tuple(np.round(np.asarray(q)[[0, 2]] / 0.25).astype(int))
    if cache is not None and key in cache: return cache[key]
    e = np.array([q[0], q[1] + HEIGHT, q[2]])
    got = [{i for i, n in look(e, yv, -12)[0].items() if n >= look.need} for yv in range(0, 360, 45)]
    if cache is not None: cache[key] = got
    return got


def view360(look, q, cache=None): return set().union(*view_bins(look, q, cache))


def sweep(bins_needed):
    """Shortest single pan covering the needed 45 deg bins (skip the largest empty gap) -> fn(arrival yaw) -> absolute yaw targets."""
    b = sorted(set(bins_needed))
    if not b: return None
    ang = [45.0 * k for k in b]
    if len(ang) == 1: lo, ext = ang[0], 0.0
    else:
        gaps = [(ang[(i + 1) % len(ang)] - ang[i]) % 360 for i in range(len(ang))]; g = int(np.argmax(gaps))
        lo = ang[(g + 1) % len(ang)]; ext = 360 - gaps[g]                  # pan from lo through ext degrees (counter-clockwise in yaw)
    def fn(yaw):
        a = yaw + wrap(lo - yaw); b_ = yaw + wrap(lo + ext - yaw)
        if abs(wrap(lo + ext - yaw)) < abs(wrap(lo - yaw)): return [b_, b_ - ext]  # start from the nearer end
        return [a, a + ext]
    return fn


def open_order(pf, S):
    """Shortest open walk through floor points S (nearest neighbour from every start, then 2-opt) -> order, length."""
    K = len(S); D = np.array([[0.0 if a == b else geo(pf, S[a], S[b])[0] for b in range(K)] for a in range(K)])
    D[~np.isfinite(D)] = 1e6
    def L(o): return sum(D[o[i], o[i + 1]] for i in range(len(o) - 1))
    best = None
    for s0 in range(K):
        o = [s0]; left = set(range(K)) - {s0}
        while left: j = min(left, key=lambda j: D[o[-1], j]); o.append(j); left.remove(j)
        imp = True
        while imp:
            imp = False
            for i in range(1, K - 1):
                for j in range(i + 1, K):
                    n = o[:i] + o[i:j + 1][::-1] + o[j + 1:]
                    if L(n) < L(o) - 1e-6: o, imp = n, True
        if best is None or L(o) < best[1]: best = (o, L(o))
    return best


def cover_route(pf, P, clr, look, frac, prune):
    """Fewest 0.75 m floor spots whose 360 deg views see frac of all objects visible from the floor (greedy set cover), walked in the
    shortest order. prune: then drop stops while the objects seen in full turns along the walked line (every 0.5 m) stay >= target.
    -> smoothed line, number of objects visible from anywhere on the floor."""
    C = cells(P, 0.75, clr >= 0.15); cache = {}; vis = [view360(look, q, cache) for q in C]
    U = set().union(*vis); target = int(np.ceil(frac * len(U))); cov = set(); S = []
    while len(cov) < target:
        j = int(np.argmax([len(v - cov) for v in vis]))
        if not vis[j] - cov: break
        S.append(j); cov |= vis[j]
    def build(stops):
        o, _ = open_order(pf, C[stops]); order = [stops[i] for i in o]; pts = [C[order[0]][None]]
        for a, b in zip(order[:-1], order[1:]):
            seg = geo(pf, C[a], C[b])[1]
            if seg is not None: pts.append(seg[1:])
        line = smooth_line(np.concatenate(pts), 15) if len(pts) > 1 else C[order[0]][None].repeat(2, 0)
        return line, order
    def forward(line):                                                   # objects straight ahead while walking (one view per 0.5 m)
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]; got = set()
        for x in np.arange(0, s[-1] - 0.3, 0.5):
            a = np.array([np.interp(x, s, line[:, k]) for k in range(3)]); b = np.array([np.interp(x + 0.3, s, line[:, k]) for k in range(3)])
            got |= {i for i, n in look(a + [0, HEIGHT, 0], yaw_of(b - a), -12)[0].items() if n >= look.need}
        return got
    line, order = build(S)
    if prune:                                                            # drop stops the walk (facing forward) + other stops already cover
        changed = True
        while changed and len(S) > 1:
            changed = False
            for j in sorted(S, key=lambda j: len(vis[j] - set().union(*[vis[k] for k in S if k != j]))):
                T = [k for k in S if k != j]; cand, o2 = build(T)
                if len((forward(cand) | set().union(*[vis[k] for k in T])) & U) >= target: S, line, order, changed = T, cand, o2, True; break
    # one pan per stop, over the bins holding objects not covered by earlier stops (or by walking toward this one)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]; done = set(); stops = []
    for j in order:
        k = int(np.argmin(np.linalg.norm((line - C[j])[:, [0, 2]], axis=1))); bins = view_bins(look, C[j], cache)
        fn = sweep([b for b in range(8) if bins[b] - done])
        if fn is not None: stops.append((float(s[k]) + 1e-3, fn))
        done |= vis[j]
    return line, len(U), stops


def curious(scene, pf, P, clr, y0, sc, tri, rng, calm=False):
    """Curious walker (uses the labels the way a person uses their eyes; the pipeline never sees them).
    Route: from 1 m floor spots, list the objects visible in a 360 deg look; walk to the spot with most not-yet-seen objects per
    (walk distance + 3 m); stop when no spot shows >= 2 new objects. Gaze, every 0.5 s: directions within +-90 deg of walking (any
    direction while standing) x pitch {-25,-12,0}; score = new objects in view (seen ones a little, more if not seen for 8 s) -
    wall share above 60% - close-ups - head turn; keep the current target unless another is clearly better. On arrival look around
    for up to 6 s while new objects remain in reach."""
    cl = rd.classes(scene); thing = np.zeros(max(cl) + 2, bool)
    for i, c in cl.items(): thing[i] = c not in STRUCT
    w, h = 48, 36; need = MIN_PX / (rd.W * rd.H) * w * h                     # rays an object needs to count as seen (~1500 px)
    def look(p, yaw, pitch):
        ids, dep = rd.cast(sc, tri, p, yaw, pitch, w, h); ids = ids.ravel(); ok = ids >= 0
        u, c = np.unique(ids[ok], return_counts=True); m = thing[u]
        wall = 1 - c[m].sum() / (w * h); near = np.mean(dep[dep > 0] < 0.6) if (dep > 0).any() else 1.0
        return dict(zip(u[m].tolist(), c[m].tolist())), wall, near
    eye = lambda q: np.array([q[0], q[1] + HEIGHT, q[2]])
    C = cells(P, 1.0, clr >= 0.15); vis = []
    for q in C:
        got = {}
        for yv in range(0, 360, 45):
            for i, n in look(eye(q), yv, -12)[0].items(): got[i] = max(got.get(i, 0), n)
        vis.append({i for i, n in got.items() if n >= need})
    seen = {}; t = 0.0; out = []; line = []; cur = C[rng.integers(len(C))]; yaw = rng.uniform(-180, 180); pitch = -12.0
    st = dict(tgt=(yaw, pitch), sc=-1e9)
    def score(p, yv, pv, now, standing, head):
        objs, wall, near = look(p, yv, pv); g = 0.0
        for i, n in objs.items():
            v = min(n / (4 * need), 1.0); last = seen.get(i)
            g += v * (1.0 if last is None else 0.35 if now - last > 8 else 0.08)
        turn = 0 if standing else abs(wrap(yv - head)) / 90
        return g - 2.0 * max(0.0, wall - 0.6) - 1.5 * near - 0.15 * turn - 0.004 * abs(wrap(yv - yaw)) - 0.01 * abs(pv + 12)
    def decide(p, now, head, standing):
        yc = np.arange(-180, 180, 20.0) if standing else head + np.arange(-90, 91, 15.0)
        best = max(((score(p, yv, pv, now, standing, head), yv, pv) for yv in yc for pv in ((-12.0,) if calm else (-25.0, -12.0, 0.0))))
        keep = score(p, *st["tgt"], now, standing, head)
        if best[0] > keep * 1.2 + 0.1: st["tgt"] = (best[1], best[2]); keep = best[0]
        st["sc"] = keep
    def frame(p, now):
        objs, _, _ = look(p, yaw, pitch)
        for i, n in objs.items():
            if n >= need: seen[i] = now
    sub = 10; dt = DT / sub
    def step(p, head, standing, now):
        nonlocal yaw, pitch
        ty, tp = st["tgt"]
        yaw += np.clip(wrap(ty - yaw), -TURN * dt, TURN * dt); pitch += np.clip(tp - pitch, -15 * dt, 15 * dt)
        return abs(wrap(ty - yaw))
    def emit(p, moving=True):
        nonlocal t
        q = eye(p); q[1] += 0.03 * np.sin(2 * np.pi * t / 1.1) if (moving or not calm) else 0.0
        out.append(dict(t=round(t, 3), pos=q.tolist(), yaw=float(yaw), pitch=float(pitch))); frame(q, t)
    visited = np.zeros(len(C), bool)
    while len(out) < MAX_FRAMES:
        visited[np.linalg.norm((C - cur)[:, [0, 2]], axis=1) < 0.6] = True
        # look around here while it pays
        stand = 0.0
        if calm:                                                         # one decision, one smooth turn, then walk on
            if not out: decide(eye(cur), t, yaw, True); yaw, pitch = st["tgt"]
            else:
                decide(eye(cur), t, yaw, True)
                while stand < 6.0 and abs(wrap(st["tgt"][0] - yaw)) > 2 and st["sc"] >= 0.4 and len(out) < MAX_FRAMES:
                    for _ in range(sub): step(cur, yaw, True, t); t += dt
                    stand += DT; emit(cur, False)
            stand = 99.0
        while stand < 6.0 and len(out) < MAX_FRAMES:
            decide(eye(cur), t, yaw, True)
            if st["sc"] < 0.4 and stand >= 1.0: break
            for _ in range(sub): step(cur, yaw, True, t); t += dt
            stand += DT; emit(cur)
        gain = np.array([len(v - set(seen)) for v in vis]); gain[visited] = 0
        cand = np.where(gain >= 2)[0]
        if not len(cand) and calm and t < MIN_T:                         # all seen too soon: revisit what was seen longest ago
            gain = np.array([sum(t - seen[i] + 1 for i in v if i in seen) for v in vis])   # weighted by time since seen
            far = np.linalg.norm((C - cur)[:, [0, 2]], axis=1); gain[far < min(1.0, 0.6 * far.max())] = 0; cand = np.where(gain > 0)[0]
        if not len(cand): break
        ds = [geo(pf, cur, C[j]) for j in cand]; val = [gain[j] / (d + 3.0) if np.isfinite(d) else -1 for j, (d, _) in zip(cand, ds)]
        j = int(np.argmax(val))
        if val[j] < 0: break
        seg = smooth_line(ds[j][1], 5); line.append(seg); cur = C[cand[j]]
        sl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))]; d = 0.0
        at = lambda x: np.array([np.interp(x, sl, seg[:, k]) for k in range(3)])
        while d < sl[-1] - 1e-3 and len(out) < MAX_FRAMES:
            v = at(min(d + 1.5, sl[-1])) - at(d); head = yaw_of(v) if np.hypot(v[0], v[2]) > 1e-3 else yaw
            decide(eye(at(d)), t, head, False)
            for _ in range(sub):
                err = step(at(d), head, False, t); side = abs(wrap(yaw - head))
                d = min(d + SPEED * dt * (0.3 if err > 45 else 0.6 if side > 60 else 1.0), sl[-1]); t += dt
            emit(at(d))
    line = np.concatenate(line) if line else cur[None].repeat(2, 0)
    return out, line, y0


def edges_line(pf, P, clr, rng):
    band = (clr >= np.percentile(clr, 30)) & (clr <= np.percentile(clr, 65))   # a strip near walls/furniture, not hugging them
    raw, _, _ = tour(pf, cells(P, 1.0, band), rng, 0.4); return smooth_line(raw, 15)


def plan(opt, scene, sc=None):
    """-> camera steps, polyline (for the map) and floor height."""
    route = "edges" if opt.startswith("edges") else "explore" if opt.startswith("explore_open") else opt
    rng = np.random.default_rng(1000 * OPTS.index(route) + rd.SCENES.index(scene))   # same route as round 1; only the gaze differs
    pf = navmesh(scene); P, y0 = rd.floor_points(pf, rng, rd.up_nav(scene))
    clr = np.array([pf.distance_to_closest_obstacle(p, 2.0) for p in P])
    area = len(P) / 4000 * pf.navigable_area
    open_ = clr >= (0.25 if (clr >= 0.25).sum() >= 20 else 0.1)   # navmesh is already eroded by the agent radius
    if opt in ("explore", "explore_nopause", "tour360"):
        T = cells(P, CELL, open_); raw, arrive, order = tour(pf, T, rng); line = smooth_line(raw)
        if opt == "explore": return move(line, [(a, "look") for a in arrive], sway(30, rng), rng), line, y0
        if opt == "explore_nopause": return move(line, [], sway(45, rng), rng), line, y0
        k = int(np.clip(round(area / 10), 2, 8)); R_ = T[order]; pick = [0]        # spread stops among the reached cells
        for _ in range(min(k, len(R_)) - 1):
            dd = np.min([np.linalg.norm((R_ - R_[i])[:, [0, 2]], axis=1) for i in pick], 0); pick.append(int(dd.argmax()))
        return move(line, [(arrive[i], "spin") for i in pick], sway(30, rng), rng), line, y0
    if opt in R4:
        route_, rules, span, ahead, wide = R4[opt]
        if sc is None: sc = rd.caster(scene)
        if route_ == "curious2": return curious(scene, pf, P, clr, y0, sc[0], sc[1], rng, calm=True)
        hf = rd.HFOV; rd.HFOV = 60.0; look = make_look(scene, *sc)       # route and labels always planned with the 60 deg lens
        line, n_vis, stops = cover_route(pf, P, clr, look, 1.0 if route_ == "cover100" else 0.9, route_ == "cover90p"); rd.HFOV = hf
        rng = np.random.default_rng(7 + rd.SCENES.index(scene))         # same sway for every variant
        steps = move(line, stops, gaze(sc[0], rules, WIDE_HFOV if wide else 60.0, rng, span, look if "targets" in rules else None), rng, ahead)
        steps[0]["coverable"] = n_vis
        return steps, line, y0
    if opt in CUR:
        if sc is None: sc = rd.caster(scene)
        return curious(scene, pf, P, clr, y0, sc[0], sc[1], rng)
    if opt in NEW:
        hfov = WIDE_HFOV if opt.endswith("_wide") else rd.HFOV; parts = set(opt.split("_"))
        if route == "edges": line = edges_line(pf, P, clr, rng)
        else: line = smooth_line(tour(pf, cells(P, CELL, open_), rng)[0])
        if sc is None: sc = rd.caster(scene)[0]
        ahead = AHEAD if "ahead" in parts else 1.0
        if opt == "edges_wide": return plan("edges", scene)[0], line, y0                 # round-1 edges gaze, wider lens
        rules = parts & {"centre", "open", "guard"}
        if not rules: return move(line, [], sway(20, rng), rng, ahead), line, y0         # edges_ahead: follow the path 2.5 m ahead
        return move(line, [], gaze(sc, rules, hfov, rng), rng, ahead), line, y0
    if opt == "edges":
        line = edges_line(pf, P, clr, rng)
        sw = sway(10, rng)
        def away(t, p, h):
            hp = pf.closest_obstacle_surface_point(p, 2.0)
            if not np.isfinite(hp.hit_dist) or hp.hit_dist > 1.8: return sw(t, p, h)
            rel = wrap(yaw_of(np.array(hp.hit_pos) - p) - h)
            return (-45.0 * np.sign(rel) if 20 < abs(rel) < 160 else 0.0) + sw(t, p, h)
        return move(line, [], away, rng), line, y0
    if opt == "wander":
        want = len(plan("explore", scene)[0]) * DT                       # same duration as explore here
        Q = P[open_]; cur = Q[rng.integers(len(Q))]; pts = [cur[None]]; L = 0.0; arrive = []; est = 0.0
        while est < want + 10:
            far = Q[np.linalg.norm((Q - cur)[:, [0, 2]], axis=1) >= 2.0]
            d, seg = geo(pf, cur, far[rng.integers(len(far))])
            if seg is None: continue
            pts.append(seg[1:]); L += d; arrive.append(L); cur = seg[-1]; est = L / SPEED + 8.0 * len(arrive)
        steps = move(smooth_line(np.concatenate(pts)), [(a, "look") for a in arrive], sway(30, rng), rng)
        n = int(round(want / DT)); return steps[:n], smooth_line(np.concatenate(pts)), y0
    raise ValueError(opt)


def run_one(job):
    """Render one (option, scene): rgb/<k>.jpg, instance/<k>.png, meta.json with per-object pixel counts per frame."""
    opt, scene = job; out = OUT / opt / scene
    if (out / "meta.json").exists() and not os.environ.get("FORCE"): return f"{opt} {scene} done"
    for d in ("rgb", "instance"): (out / d).mkdir(parents=True, exist_ok=True)
    from replica_ptex import PTex
    rd.HFOV = WIDE_HFOV if opt.endswith("_wide") else 60.0               # read at call time by PTex.render and rd.cast (workers are reused)
    sc, tri_obj = rd.caster(scene)
    if opt in R4: rd.HFOV = WIDE_HFOV if R4[opt][4] else 60.0
    steps, line, y0 = plan(opt, scene, (sc, tri_obj) if opt in CUR or opt in R4 else sc); pt = PTex(scene); cl = rd.classes(scene)
    undef = [i for i, c in cl.items() if c in ("undefined", "")]; counts = []
    for k, st in enumerate(steps):
        rgb, dep = pt.render(st["pos"], st["yaw"], st["pitch"]); sem, dc = rd.cast(sc, tri_obj, st["pos"], st["yaw"], st["pitch"])
        bad = ~((dep > 0) & (np.abs(dc - dep) < 0.03 + 0.03 * dep)) | (sem < 0) | np.isin(sem, undef) | ~np.isin(sem, list(cl))
        ins = np.where(bad, 0, sem + 1).astype(np.uint16)
        Image.fromarray(rgb).save(out / f"rgb/{k}.jpg", quality=92); Image.fromarray(ins).save(out / f"instance/{k}.png")
        u, c = np.unique(ins, return_counts=True); counts.append({int(a) - 1: int(b) for a, b in zip(u, c) if a > 0})
        st["idx"] = k
    json.dump(dict(scene=scene, option=opt, hfov=rd.HFOV, floor_y=y0, path=line[::4].tolist(), frames=steps, counts=counts), open(out / "meta.json", "w"))
    return f"{opt} {scene} {len(steps)} frames"


def stats(scene, counts):
    cl = rd.classes(scene); things = {i for i, c in cl.items() if c not in STRUCT}
    seen = {}
    for k, cf in enumerate(counts):
        for i, n in cf.items():
            i = int(i)                                                  # json turns the ids into strings
            if i in things and n >= MIN_PX: seen.setdefault(i, []).append(k)
    gaps = [np.diff(v) for v in seen.values()]; back = [g[g >= GAP] for g in gaps]
    nb = sum(1 for g in back if len(g)); allg = np.concatenate([g for g in back if len(g)]) if nb else np.zeros(1)
    return dict(frames=len(counts), seen=len(seen), total=len(things), back=nb, gap_s=float(np.median(allg) * DT))


def baseline_counts(scene):
    """Current paths (replica/extracted) as the reference."""
    e = rd.EXT / scene; n = len(json.load(open(e / "meta.json"))["frames"]); out = []
    for k in range(n):
        u, c = np.unique(np.asarray(Image.open(e / f"instance/{k}.png")), return_counts=True)
        out.append({int(a) - 1: int(b) for a, b in zip(u, c) if a > 0})
    return out


def page():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    P = OUT / "page"; (P / "v").mkdir(parents=True, exist_ok=True); (P / "m").mkdir(exist_ok=True)
    ff = "/work/11808/shumera/ls6/miniforge3/bin/ffmpeg"; table = {}
    for scene in TEST:
        table[(scene, "current")] = stats(scene, baseline_counts(scene))
        for opt in OPTS:
            d = OUT / opt / scene; mf = d / "meta.json"
            if not mf.exists(): continue
            meta = json.load(open(mf)); st = stats(scene, meta["counts"]); fr = meta["frames"]
            pos = np.array([f["pos"] for f in fr]); st["path_m"] = float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum())
            table[(scene, opt)] = st
            subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "2", "-i", str(d / "rgb/%d.jpg"), "-vf", "scale=480:-2",
                            "-c:v", "libx264", "-crf", "27", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(P / f"v/{opt}_{scene}.mp4")], check=True)
            img, lo, px = rd.topdown(scene, dict(floor_y=meta["floor_y"], path=meta["path"] + pos.tolist()))
            fig, ax = plt.subplots(figsize=(5, 5)); ax.imshow(img); ax.set_axis_off()
            uv = (pos[:, [0, 2]] - lo) / px; ax.plot(uv[:, 0], uv[:, 1], "-", color="#1f4e9c", lw=1, alpha=0.7)
            ax.scatter(uv[:, 0], uv[:, 1], c=np.arange(len(uv)), cmap="viridis", s=4, zorder=3)
            ax.plot(*uv[0], "o", color="#2ca02c", ms=8, mec="k", zorder=4); ax.plot(*uv[-1], "s", color="#d62728", ms=7, mec="k", zorder=4)
            fig.savefig(P / f"m/{opt}_{scene}.jpg", dpi=100, bbox_inches="tight", pil_kwargs=dict(quality=85)); plt.close(fig)
    json.dump({f"{a}|{b}": v for (a, b), v in table.items()}, open(P / "stats.json", "w"), indent=1)
    print(json.dumps({f"{a}|{b}": v for (a, b), v in table.items()}, indent=1))


def page2(opts=("current", "edges", *NEW, *CUR), name="page2", scenes=TEST):
    """Round 2 material -> paths_test/page2/: videos, maps with gaze arrows (red = mostly wall), filmstrips, per-frame wall share."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    P = OUT / name
    for d in ("v", "m", "f"): (P / d).mkdir(parents=True, exist_ok=True)
    ff = "/work/11808/shumera/ls6/miniforge3/bin/ffmpeg"; table = {}; N = rd.W * rd.H
    for scene in scenes:
        cl = rd.classes(scene); struct = {i for i, c in cl.items() if c in STRUCT}
        for opt in opts:
            d = rd.EXT / scene if opt == "current" else OUT / opt / scene; mf = d / "meta.json"
            if not mf.exists(): continue
            meta = json.load(open(mf)); fr = meta["frames"]
            counts = baseline_counts(scene) if opt == "current" else meta["counts"]
            st = stats(scene, counts); pos = np.array([f["pos"] for f in fr]); yaw = np.array([f["yaw"] for f in fr])
            share = np.array([sum(n for i, n in cf.items() if int(i) in struct) / N for cf in counts])
            nobj = np.array([sum(1 for i, n in cf.items() if int(i) not in struct and n >= MIN_PX) for cf in counts])
            st.update(coverable=fr[0].get("coverable"), path_m=float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()), hfov=meta.get("hfov", rd.HFOV),
                      wall85=float(np.mean(share > 0.85)), wall_mean=float(share.mean()), few=float(np.mean(nobj <= 1)),
                      share=[round(float(x), 3) for x in share], nobj=nobj.tolist())
            table[f"{scene}|{opt}"] = st
            v = P / f"v/{opt}_{scene}.mp4"
            if not v.exists():
                subprocess.run([ff, "-y", "-loglevel", "error", "-framerate", "2", "-i", str(d / "rgb/%d.jpg"), "-vf", "scale=480:-2",
                                "-c:v", "libx264", "-crf", "27", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(v)], check=True)
            img, lo, px = rd.topdown(scene, dict(floor_y=meta["floor_y"], path=meta["path"] + pos.tolist()))
            fig, ax = plt.subplots(figsize=(5, 5)); ax.imshow(img); ax.set_axis_off()
            uv = (pos[:, [0, 2]] - lo) / px; ax.plot(uv[:, 0], uv[:, 1], "-", color="#777", lw=1, alpha=0.8)
            a = np.radians(yaw); dv = np.stack([-np.sin(a), -np.cos(a)], 1) * 0.45 / px
            for k in range(0, len(uv), 2):
                bad = share[k] > 0.85
                ax.annotate("", uv[k] + dv[k], uv[k], arrowprops=dict(arrowstyle="-|>", lw=1.2 if bad else 0.7, mutation_scale=7,
                            color="#e4002b" if bad else "#1f4e9c", alpha=0.95 if bad else 0.55))
            ax.plot(*uv[0], "o", color="#2ca02c", ms=8, mec="k", zorder=4); ax.plot(*uv[-1], "s", color="#111", ms=7, mec="k", zorder=4)
            fig.savefig(P / f"m/{opt}_{scene}.jpg", dpi=100, bbox_inches="tight", pil_kwargs=dict(quality=85)); plt.close(fig)
            ks = np.linspace(0, len(fr) - 1, 8).round().astype(int); tw, th = 240, 180
            sheet = Image.new("RGB", (4 * tw, 2 * th), "white")
            for j, k in enumerate(ks):
                im = Image.open(d / f"rgb/{k}.jpg").convert("RGB").resize((tw, th))
                if share[k] > 0.85:
                    from PIL import ImageDraw; ImageDraw.Draw(im).rectangle([0, 0, tw - 1, th - 1], outline=(228, 0, 43), width=5)
                sheet.paste(im, ((j % 4) * tw, (j // 4) * th))
            sheet.save(P / f"f/{opt}_{scene}.jpg", quality=80)
            print(scene, opt, f"wall85 {st['wall85']:.0%} few {st['few']:.0%} seen {st['seen']}/{st['total']} back {st['back']}", flush=True)
    json.dump(table, open(P / "stats.json", "w"))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "run":
        from multiprocessing import get_context
        jobs = [(o, s) for s in (args or TEST) for o in os.environ.get("OPTS", ":".join(R4)).split(":")]
        with get_context("spawn").Pool(int(os.environ.get("NP", 8))) as pool:
            for r in pool.imap_unordered(run_one, jobs): print(r, flush=True)
    elif cmd == "page": page()
    elif cmd == "page2": page2()
    elif cmd == "page4": page2(tuple(R4), "page4")
    elif cmd == "final": page2(("current",), "final", rd.SCENES)          # the rendered 18 scenes (replica/extracted) for approval
