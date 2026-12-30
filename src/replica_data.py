"""Replica: camera paths, rendering (RGB + GT instance / ignore / depth) and the camera-path figure.

  python replica_data.py render [scene ...]   needs a GPU (habitat-sim, headless EGL); env /work/.../envs/habitat
  python replica_data.py figure               HTML page: per scene a top-down map with the path + 2 random windows of 5 frames

Paths (default, PATHS=curious, chosen 2026-12-23): the fixed curious walker of replica_paths.py (option curious2): walk to the floor spot
that shows the most not-yet-seen objects per metre, look toward new objects and away from walls, one smooth turn on arrival, stop when no
spot shows >= 2 new objects; 0.5 m/s, turns <= 30 deg/s, head height 1.5 m. PATHS=tour gives the round-0 waypoint tours (plan + walk).
One frame every 0.5 s (as ScanNet), 640x480, hfov 60. Seed 0.
Output per scene in $FLOWGRAPH_DATA/replica/extracted/<scene>/ (same layout as ScanNet++): rgb/<i>.jpg, instance/<i>.png (uint16,
object id + 1, 0 = none), ignore/<i>.png (no hit or class "undefined"), depth/<i>.png (mm), objects.json, meta.json (written last).
"""
import json, os, sys
from pathlib import Path
import numpy as np
from PIL import Image

R = Path(os.environ.get("FLOWGRAPH_DATA", "/work/11808/shumera/ls6/flowgraph_shared_resources")) / "replica"
RAW, EXT = R / "raw/data", R / "extracted"
SCENES = ["apartment_0", "apartment_1", "apartment_2", "frl_apartment_0", "frl_apartment_1", "frl_apartment_2", "frl_apartment_3",
          "frl_apartment_4", "frl_apartment_5", "hotel_0", "office_0", "office_1", "office_2", "office_3", "office_4",
          "room_0", "room_1", "room_2"]
W, H, HFOV, DT = 640, 480, 60.0, 0.5
SPEED, TURN, HEIGHT, MAX_FRAMES = 0.5, 30.0, 1.5, 480       # m/s, deg/s, m above floor, 4 min cap
STRUCT_WORDS = {"wall", "floor", "ceiling"}


def sim_for(scene):
    import habitat_sim, magnum as mn
    b = habitat_sim.SimulatorConfiguration()
    b.scene_dataset_config_file = str(RAW / "replica.scene_dataset_config.json"); b.scene_id = scene
    b.enable_physics = False; b.gpu_device_id = 0; b.random_seed = 0
    specs = []
    for uuid, t in [("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH)]:
        sp = habitat_sim.CameraSensorSpec(); sp.uuid = uuid; sp.sensor_type = t; sp.resolution = mn.Vector2i(H, W); sp.position = mn.Vector3(0, 0, 0); sp.hfov = mn.Deg(HFOV)
        specs.append(sp)
    sim = habitat_sim.Simulator(habitat_sim.Configuration(b, [habitat_sim.agent.AgentConfiguration(sensor_specifications=specs)]))
    if not sim.pathfinder.is_loaded:
        ns = habitat_sim.NavMeshSettings(); ns.set_defaults(); ns.agent_radius = 0.25; ns.agent_height = 1.5
        sim.recompute_navmesh(sim.pathfinder, ns)
    return sim


def up_nav(scene):
    """Up direction in the navmesh frame, from info_semantic.json gravity_dir (room_2 is tilted ~9 deg; most scenes < 2 deg)."""
    g = -np.array(json.load(open(RAW / scene / "habitat/info_semantic.json"))["gravity_dir"], float); g /= np.linalg.norm(g)
    return np.array([g[0], g[2], -g[1]])


def floor_points(pf, rng, up=(0, 1, 0), n=4000):
    """Navigable points on the main floor: biggest island, and the most common height along `up` (drops furniture tops, stairs, upper floors)."""
    P = np.array([pf.get_random_navigable_point() for _ in range(n)])
    rad = np.array([pf.island_radius(p) for p in P]); P = P[rad >= rad.max() - 1e-3]
    hgt = P @ np.asarray(up); vals, cnt = np.unique(np.round(hgt, 1), return_counts=True); y0 = vals[cnt.argmax()]
    return P[np.abs(hgt - y0) < 0.15], float(y0)


CLEAR, MIN_LEN = 0.5, 30.0                                      # m from obstacles; minimum path length (60 s at 0.5 m/s)


def plan(pf, rng, up=(0, 1, 0)):
    """Tours over farthest-point waypoints (kept >= 0.6 m from obstacles), joined by geodesic paths, repeated until >= MIN_LEN,
    pushed CLEAR m away from obstacles and smoothed."""
    import habitat_sim
    P, y0 = floor_points(pf, rng, up)
    clr = np.array([pf.distance_to_closest_obstacle(p, 2.0) for p in P])
    area = len(P) / 4000 * pf.navigable_area if pf.navigable_area > 0 else 20
    small = area < 10                                                  # cramped rooms (office_1): keep waypoints near walls too
    Q = P[clr >= (0.2 if small else min(0.6, np.percentile(clr, 60)))]
    k = int(np.clip(area / 2.5, 6, 20))
    def geo(a, b):
        sp = habitat_sim.ShortestPath(); sp.requested_start = a; sp.requested_end = b
        return (sp.geodesic_distance, np.array(sp.points)) if pf.find_path(sp) else (np.inf, None)
    pts, wps, cur, L = [], [], None, 0.0
    for tour in range(6):
        wp = [Q[rng.integers(len(Q))]] if cur is None else [cur]       # farthest-point sampling on the floor plane
        for _ in range(k - 1):
            d = np.min([np.linalg.norm((Q - w)[:, [0, 2]], axis=1) for w in wp], 0); wp.append(Q[d.argmax()])
        if cur is None: pts.append(wp[0][None])
        left = list(range(1, k)); here = wp[0]                       # nearest-neighbour tour by geodesic distance
        while left:
            ds = [geo(here, wp[j]) for j in left]; j = int(np.argmin([d for d, _ in ds])); d, seg = ds[j]; idx = left.pop(j)
            if seg is None or not np.isfinite(d): continue
            pts.append(seg[1:]); here = wp[idx]; wps.append(here); L += d
        cur = here
        if L >= MIN_LEN: break
    pts = np.concatenate(pts)
    def resample(x, step=0.05):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]; q = np.arange(0, s[-1], step)
        return np.stack([np.interp(q, s, x[:, i]) for i in range(3)], 1)
    def smooth(x, k_=21):
        ker = np.ones(k_) / k_; pad = np.pad(x, ((k_ // 2, k_ // 2), (0, 0)), mode="edge")
        return np.stack([np.convolve(pad[:, i], ker, "valid") for i in range(3)], 1)
    K_ = 9 if small else 21                                           # smoothing window: 0.45 m in small rooms, 1 m otherwise
    line = smooth(resample(pts), K_)
    clear = 0.3 if small else CLEAR
    for _ in range(3):                                                # push away from walls and furniture
        for i, p in enumerate(line):
            d = pf.distance_to_closest_obstacle(p, clear + 0.1)
            if d < clear:
                h = pf.closest_obstacle_surface_point(p, clear + 0.1); n = np.array(p) - np.array(h.hit_pos); n[1] = 0
                if np.linalg.norm(n) > 1e-4:
                    q = p + n / np.linalg.norm(n) * (clear - d) * 0.7
                    if pf.is_navigable(q): line[i] = q
        line = smooth(line, K_)
    return line, np.array(wps), y0


def walk(line, rng, score=None):
    """Time steps along the line: position, yaw (deg, 0 = looking along -z) and pitch. Every 0.5 s the gaze target is the best of 7
    directions within +-90 deg of the walking direction (score = open view + objects in sight, from render()); turning is rate-limited (TURN deg/s)
    and walking slows while turning."""
    seg = np.linalg.norm(np.diff(line, axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]
    def at(d): return np.array([np.interp(d, s, line[:, i]) for i in range(3)])
    def heading(d):
        a, b = at(d), at(min(d + 1.0, s[-1])); v = b - a
        return None if np.hypot(v[0], v[2]) < 1e-3 else np.degrees(np.arctan2(-v[0], -v[2]))
    ph2 = rng.uniform(0, 2 * np.pi)
    d, yaw, out, t, target = 0.0, heading(0.0) or 0.0, [], 0.0, None
    sub = 10; dt = DT / sub                                         # integrate at 20 Hz, keep every 10th (0.5 s)
    while d < s[-1] - 1e-3 and len(out) < MAX_FRAMES:
        h = heading(d); h = yaw if h is None else h; p = at(d); p[1] += HEIGHT
        if score is not None:
            cands = [h + o for o in (-90, -60, -30, 0, 30, 60, 90)] + ([target] if target is not None else [])
            sc = [score(p, c) - 0.002 * abs((c - h + 180) % 360 - 180) for c in cands]
            best = int(np.argmax(sc))
            if target is None or sc[best] > sc[-1] + 0.05: target = cands[best]
            target = h + np.clip((target - h + 180) % 360 - 180, -90, 90)        # never look backwards
        else: target = h
        for i in range(sub):
            err = (target - yaw + 180) % 360 - 180; yaw += np.clip(err, -TURN * dt, TURN * dt)
            d = min(d + SPEED * dt * (0.3 if abs(err) > 45 else 1.0), s[-1]); t += dt
        pitch = -12 + 6 * np.sin(2 * np.pi * t / 13.0 + ph2)
        p = at(d); p[1] += HEIGHT + 0.03 * np.sin(2 * np.pi * t / 1.1)                      # head height + small bob
        out.append(dict(t=round(t, 3), pos=p.tolist(), yaw=float(yaw), pitch=float(pitch)))
    return out


def tone(rgb):
    """Unused since 2026-12-21 (RGB now from replica_ptex). One fixed brightness curve for every scene (raw Replica textures render dark): gain 1.15, gamma 0.75."""
    return np.clip(255 * 1.15 * (rgb.astype(np.float32) / 255) ** 0.75, 0, 255).astype(np.uint8)


def classes(scene):
    info = json.load(open(RAW / scene / "habitat/info_semantic.json"))
    cls = {c["id"]: c["name"] for c in info["classes"]}
    return {int(o["id"]): cls.get(o["class_id"], "undefined") for o in info["objects"] if o}


def caster(scene):
    """Open3D ray caster over habitat/mesh_semantic.ply (Replica's z-up frame) + object id per triangle (quads split in two)."""
    import open3d as o3d
    from plyfile import PlyData
    ply = PlyData.read(str(RAW / scene / "habitat/mesh_semantic.ply")); v = ply["vertex"]
    V = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float32); F = ply["face"]; fid = np.asarray(F["object_id"]).astype(np.int64)
    vi = F["vertex_indices"]; n = np.array([len(x) for x in vi]); tris, obj = [], []
    for m in np.unique(n):                                           # fan triangulation per polygon size
        sel = np.where(n == m)[0]; poly = np.stack([vi[i] for i in sel]).astype(np.int64)
        for j in range(1, m - 1): tris.append(poly[:, [0, j, j + 1]]); obj.append(fid[sel])
    T = np.concatenate(tris); sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(V), o3d.core.Tensor(T.astype(np.uint32)))
    return sc, np.concatenate(obj)


def rotm(yaw, pitch):
    """Camera-to-world rotation in Replica's z-up frame: navmesh yaw (about y) then pitch (about x), then +90 deg about x (y up -> z up)."""
    a, b = np.radians(yaw), np.radians(pitch)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) @ Ry @ Rx


def cast(sc, tri_obj, p, yaw, pitch, w=W, h=H):
    """-> object id per pixel (-1 = no hit) and z-depth, for a camera at navmesh-frame position p (habitat convention: x right, y up, looks -z)."""
    import open3d as o3d
    f = w / 2 / np.tan(np.radians(HFOV) / 2); u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    d = np.stack([(u - w / 2) / f, -(v - h / 2) / f, -np.ones_like(u)], -1).reshape(-1, 3) @ rotm(yaw, pitch).T
    o = np.broadcast_to(np.array([p[0], -p[2], p[1]], np.float32), d.shape)
    r = sc.cast_rays(o3d.core.Tensor(np.concatenate([o, d], 1).astype(np.float32)))
    th = r["t_hit"].numpy().reshape(h, w); pid = r["primitive_ids"].numpy().reshape(h, w).astype(np.int64)
    hit = np.isfinite(th); ids = np.where(hit, tri_obj[np.where(hit, pid, 0)], -1)
    return ids, np.where(hit, th, 0.0)


def render(scene):
    import habitat_sim, quaternion  # noqa: F401
    from habitat_sim.utils.common import quat_from_angle_axis
    sys.path.insert(0, str(Path(__file__).parent)); from sn_common import word_to_nyu
    out = EXT / scene
    if (out / "meta.json").exists() and not os.environ.get("FORCE"): print(scene, "done"); return
    for d in ["rgb", "instance", "ignore", "depth"]: (out / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SCENES.index(scene))                # seed 0 + scene index
    sim = sim_for(scene); pf = sim.pathfinder
    cl = classes(scene); sem_cls = {}
    ag = sim.get_agent(0); FIX = quat_from_angle_axis(np.pi / 2, np.array([1.0, 0, 0]))
    def pose(p, yaw, pitch):                                         # RGB + depth from habitat, rendered in Replica's z-up frame
        q = quat_from_angle_axis(np.radians(yaw), np.array([0, 1.0, 0])) * quat_from_angle_axis(np.radians(pitch), np.array([1.0, 0, 0]))
        s_ = habitat_sim.AgentState(); s_.position = np.array([p[0], -p[2], p[1]], np.float32); s_.rotation = FIX * q
        ag.set_state(s_, reset_sensors=True); return sim.get_sensor_observations()
    sc, tri_obj = caster(scene)
    from replica_ptex import PTex; pt = PTex(scene)                  # RGB from Replica's textures (habitat 0.3 draws vertex colours)
    things = {i for i, c in cl.items() if c not in ("undefined", "", "wall", "floor", "ceiling", "door", "window", "rug", "mat", "blinds", "beam", "pillar", "vent")}
    def score(p, yaw):                                               # open view (depth) + number of objects with >= 1% of the image (160x120 rays)
        ids, dep = cast(sc, tri_obj, p, yaw, -12, 160, 120); u, cnt = np.unique(ids, return_counts=True)
        nobj = sum(1 for i, c in zip(u, cnt) if int(i) in things and c >= 0.01 * ids.size)
        close = float(np.median(dep)) < 0.8                            # something right in front of the lens: turn away
        return 0.35 * float(np.clip(dep, 0, 4).mean() / 4) + 0.65 * min(nobj, 8) / 8 - (0.6 if close else 0)
    if os.environ.get("PATHS", "curious") == "curious":              # chosen 2026-12-23: fixed curious walker (replica_paths.py, option curious2)
        import replica_paths as rp
        steps, line, y0 = rp.plan("curious2", scene, (sc, tri_obj)); wp = np.zeros((0, 3))
    else: line, wp, y0 = plan(pf, rng, up_nav(scene)); steps = walk(line, rng, score)   # round-0 paths (PATHS=tour)
    nyu = {}
    for i, c in cl.items():
        w = c.replace("-", " ").lower(); nyu[i] = {"wall": 1, "floor": 2, "ceiling": 22}.get(w) or word_to_nyu(w) or 40
    frames = []; seen = set(); agree_share = []
    for k, st in enumerate(steps):
        o = pose(st["pos"], st["yaw"], st["pitch"])
        Image.fromarray(pt.render(st["pos"], st["yaw"], st["pitch"])[0]).save(out / f"rgb/{k}.jpg", quality=95)   # real PTex textures
        dep = o["depth"]; sem, dcast = cast(sc, tri_obj, st["pos"], st["yaw"], st["pitch"])
        agree = (dep > 0) & (np.abs(dcast - dep) < 0.03 + 0.03 * dep)      # labels from the semantic mesh must sit on the rendered surface
        bad = ~agree | (sem < 0) | np.isin(sem, [i for i, c in cl.items() if c in ("undefined", "")]) | ~np.isin(sem, list(cl))
        agree_share.append(float(agree[dep > 0].mean()) if (dep > 0).any() else 1.0)
        ins = np.where(bad, 0, sem + 1).astype(np.uint16); seen |= set(np.unique(ins).tolist())
        Image.fromarray(ins).save(out / f"instance/{k}.png"); Image.fromarray((bad * 255).astype(np.uint8)).save(out / f"ignore/{k}.png")
        Image.fromarray(np.clip(dep * 1000, 0, 65535).astype(np.uint16)).save(out / f"depth/{k}.png")
        frames.append(dict(idx=k, t=st["t"], pos=st["pos"],
                           yaw=st["yaw"], pitch=st["pitch"], ignore_share=float(bad.mean())))
    objs = {i + 1: dict(label=c, nyu=int(nyu[i])) for i, c in cl.items() if c not in ("undefined", "")}
    json.dump(objs, open(out / "objects.json", "w"))
    fx = W / 2 / np.tan(np.radians(HFOV) / 2)
    json.dump(dict(scene=scene, dt=DT, K=[[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], hfov=HFOV, floor_y=y0, waypoints=wp.tolist(),
                   paths=os.environ.get("PATHS", "curious"), rgb_source="ptex",
                   path=line[::4].tolist(), depth_agreement=float(np.mean(agree_share)), n_objects_seen=len(seen - {0}), frames=frames), open(out / "meta.json", "w"))
    sim.close(); print(scene, len(frames), "frames", f"{len(frames) * DT / 60:.1f} min", "label/depth agreement %.3f" % np.mean(agree_share), flush=True)


# ---------------- figure ----------------
def topdown(scene, meta, px=0.03):
    """Semantic floor plan: mesh points 0.05-2.0 m above the floor, top-most drawn, walls dark, objects coloured by id. Habitat frame (x, -z)."""
    from plyfile import PlyData
    ply = PlyData.read(str(RAW / scene / "habitat/mesh_semantic.ply")); v = ply["vertex"]
    P = np.stack([v["x"], v["y"], v["z"]], 1); F = ply["face"]; fid = np.asarray(F["object_id"])
    vid = np.full(len(P), -1); idx = F["vertex_indices"]
    for k in range(0, len(fid), 1): vid[idx[k]] = fid[k]
    Q = np.stack([P[:, 0], P[:, 2], -P[:, 1]], 1)                    # raw z-up -> habitat y-up
    cl = classes(scene); y0 = meta["floor_y"]; hgt = Q @ up_nav(scene) - y0
    keep = (hgt > 0.05) & (hgt < 2.0) & np.array([cl.get(int(i), "") != "ceiling" for i in vid])
    path = np.array(meta["path"]); lo = np.minimum(Q[keep][:, [0, 2]].min(0), path[:, [0, 2]].min(0)) - 0.3
    hi = np.maximum(Q[keep][:, [0, 2]].max(0), path[:, [0, 2]].max(0)) + 0.3
    w, h = ((hi - lo) / px).astype(int) + 1; img = np.full((h, w, 3), 248, np.uint8)
    q = Q[keep]; ids = vid[keep]; o = np.argsort(q[:, 1]); q, ids = q[o], ids[o]
    c = ((q[:, [0, 2]] - lo) / px).astype(int)
    pal = (np.random.default_rng(1).uniform(90, 230, (max(cl) + 2, 3))).astype(np.uint8)
    col = pal[np.clip(ids, 0, len(pal) - 1)]
    wall = np.array([cl.get(int(i), "") in ("wall", "door", "window", "undefined", "") for i in ids]); col[wall] = (70, 70, 70)
    img[c[:, 1], c[:, 0]] = col
    return img, lo, px


def figure(out_html=None):
    import base64, io
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rng = np.random.default_rng(0); out_html = out_html or (R / "figures/camera_paths.html"); out_html.parent.mkdir(parents=True, exist_ok=True)
    def b64(fig):
        bio = io.BytesIO(); fig.savefig(bio, format="jpg", dpi=110, bbox_inches="tight", pil_kwargs=dict(quality=85)); plt.close(fig)
        return base64.b64encode(bio.getvalue()).decode()
    rows, summ = [], []
    for s in SCENES:
        mf = EXT / s / "meta.json"
        if not mf.exists(): continue
        meta = json.load(open(mf)); fr = meta["frames"]; n = len(fr)
        starts = sorted(rng.choice(n - 4, 2, replace=False).tolist()) if n >= 10 else [0, max(0, n - 5)]
        pos = np.array([f["pos"] for f in fr]); yaw = np.array([f["yaw"] for f in fr])
        step = np.linalg.norm(np.diff(pos, axis=0), axis=1); turn = np.abs((np.diff(yaw) + 180) % 360 - 180)
        L = float(step.sum()); summ.append((s, n, n * DT / 60, L, np.median(step), np.percentile(turn, 95), meta["n_objects_seen"], np.mean([f["ignore_share"] for f in fr])))
        img, lo, px = topdown(s, meta)
        fig = plt.figure(figsize=(17, 6.3)); gs = fig.add_gridspec(2, 6, width_ratios=[2.6, 1, 1, 1, 1, 1], wspace=0.04, hspace=0.12)
        ax = fig.add_subplot(gs[:, 0]); ax.imshow(img); ax.set_axis_off()
        uv = (pos[:, [0, 2]] - lo) / px; ax.plot(uv[:, 0], uv[:, 1], "-", color="#1f4e9c", lw=1.2, alpha=0.8)
        ax.scatter(uv[:, 0], uv[:, 1], c=np.arange(n), cmap="viridis", s=5, zorder=3)
        ax.plot(*uv[0], "o", color="#2ca02c", ms=9, mec="k", zorder=4); ax.plot(*uv[-1], "s", color="#d62728", ms=8, mec="k", zorder=4)
        for wi, (st, colr) in enumerate(zip(starts, ["#ff7f0e", "#e377c2"])):
            seg = uv[st:st + 5]; ax.plot(seg[:, 0], seg[:, 1], "-", color=colr, lw=5, alpha=0.9, zorder=5)
            for j in range(st, min(st + 5, n)):                          # view direction arrows
                a = np.radians(fr[j]["yaw"]); ax.arrow(uv[j, 0], uv[j, 1], -np.sin(a) * 12, -np.cos(a) * 12, color=colr, width=1.2, head_width=6, zorder=6)
            ax.annotate("AB"[wi], uv[st], xytext=(6, 6), textcoords="offset points", color=colr, fontsize=13, weight="bold")
        ax.set_title(f"{s}: {n} frames ({n * DT / 60:.1f} min), path {L:.0f} m  (green start, red end, dots coloured by time)", fontsize=10, loc="left")
        for wi, st in enumerate(starts):
            for j in range(5):
                if st + j >= n: continue
                a2 = fig.add_subplot(gs[wi, j + 1]); a2.imshow(Image.open(EXT / s / f"rgb/{st + j}.jpg")); a2.set_xticks([]); a2.set_yticks([])
                for sp_ in a2.spines.values(): sp_.set_color(["#ff7f0e", "#e377c2"][wi]); sp_.set_linewidth(2.5)
                a2.set_title(f"{'AB'[wi]} frame {st + j}  t={fr[st + j]['t']:.1f}s", fontsize=8)
        rows.append(f'<h3 id="{s}">{s}</h3><img src="data:image/jpeg;base64,{b64(fig)}" style="width:100%;max-width:1700px">')
    tab = "".join(f"<tr><td><a href='#{a}'>{a}</a></td><td>{b}</td><td>{c:.1f}</td><td>{d:.0f}</td><td>{e:.2f}</td><td>{f:.0f}</td><td>{g}</td><td>{h:.0%}</td></tr>"
                  for a, b, c, d, e, f, g, h in summ)
    tot = sum(x[1] for x in summ)
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Replica camera paths</title><meta name="claude:search" content="A figure page of rendered camera paths through 18 Replica indoor scenes. Each scene shows a top-down floor plan with the walked path coloured by time and two random windows of five consecutive frames beside it, plus a summary table of frames, path length, turning and objects seen."><style>
body{{font-family:system-ui,sans-serif;margin:24px;color:#222}} table{{border-collapse:collapse}} td,th{{border:1px solid #ccc;padding:3px 8px;text-align:right}}
td:first-child{{text-align:left}} h3{{margin-top:28px}}</style></head><body>
<h2>Replica camera paths (18 scenes, {tot} frames at 0.5 s)</h2>
<p>Each path walks the main floor at head height (1.5 m), 0.5 m/s, turning at most 30&deg;/s, looking every 0.5 s toward the best of 7 directions (most objects in view, open view, no close-ups), pitch
&minus;12&deg; &plusmn; 6&deg;. Left: top-down plan of the scene (mesh 5 cm&ndash;2 m above the floor, walls grey, objects coloured), path dots coloured by time.
Right: two random windows (A, B) of 5 consecutive frames, also drawn thick on the map with view arrows.</p>
<table><tr><th>scene</th><th>frames</th><th>min</th><th>path m</th><th>median step m</th><th>95% turn/frame &deg;</th><th>objects seen</th><th>ignore px</th></tr>{tab}</table>
{''.join(rows)}</body></html>"""
    out_html.write_text(html); print(out_html)


def rgb_ptex(scene):
    """Rewrite rgb/<k>.jpg of a rendered scene with the real textures (same poses, so labels/depth/ignore stay valid)."""
    import time
    from replica_ptex import PTex
    out = EXT / scene; mk = out / ".rgb_ptex"
    if mk.exists() and not os.environ.get("FORCE"): return f"{scene} done"
    t0 = time.time(); pt = PTex(scene); meta = json.load(open(out / "meta.json")); agree = []
    for st in meta["frames"]:
        rgb, dep = pt.render(st["pos"], st["yaw"], st["pitch"])
        Image.fromarray(rgb).save(out / f"rgb/{st['idx']}.jpg", quality=95)
        if st["idx"] % 20 == 0:                                      # spot check alignment with the saved depth
            od = np.asarray(Image.open(out / f"depth/{st['idx']}.png")).astype(float) / 1000; ok = (od > 0) & (dep > 0)
            agree.append(float((np.abs(dep - od)[ok] < 0.03 + 0.03 * od[ok]).mean()))
    meta["rgb_source"] = "ptex"; json.dump(meta, open(out / "meta.json", "w")); mk.touch()
    return f"{scene} {len(meta['frames'])} frames {time.time() - t0:.0f}s depth agreement min {min(agree):.4f}"


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "render":
        for s in args or SCENES: render(s)
    elif cmd == "rgb":                                               # redo only rgb/*.jpg from the saved poses with the PTex textures
        from multiprocessing import get_context
        todo = sorted(args or SCENES, key=lambda s: -len(json.load(open(EXT / s / "meta.json"))["frames"]))
        with get_context("spawn").Pool(int(os.environ.get("NP", 6))) as pool:
            for r in pool.imap_unordered(rgb_ptex, todo): print(r, flush=True)
    elif cmd == "figure": figure()
