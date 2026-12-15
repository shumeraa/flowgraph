"""Score M1 (recover), M2 (re-identify) and M3 (gap filling) with the 3D identity check on the saved dev runs, split by whether ScanNet
annotates the object. No model calls. Writes out/id3d/{calib2,links,m1miss,m2miss,m3}.json and prints tables (95% CI: bootstrap over scenes)."""
import json, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np
from sn_common import DEV, OUT, MIN_AREA
from sg_pipeline import canon, MAXGAP, MIN_STATED
from id3d import Scene
from id3d_validate import load_run
D3 = OUT / "id3d"


def tracks(fr):
    T = defaultdict(list)
    for i, f in enumerate(fr):
        for b, d in enumerate(f["dets"]):
            if d["track"] is not None: T[d["track"]].append((i, b))
    return T


def links(T): return {(p, q) for L in T.values() for p, q in zip(L, L[1:])}


def one(s):
    S = Scene(s); R = dict(calib2=[], links=[], m1miss=[], m2miss=[], m3=[])
    runs = {v: load_run(s, v)[0] for v in ("rel", "m1", "m2", "m2s")}; mk = {v: load_run(s, v)[1] for v in ("m1", "m2", "m2s")}; mk["rel"] = mk["m2"]
    for v in ("m1", "m2s", "rel"):                                                    # the shared detections must be identical across runs
        for x, y in zip(runs[v], runs["m2"]):
            assert [d["type"] for d in x["dets"] if d["src"] == "vlm"] == [d["type"] for d in y["dets"]], (s, v)
    T = {v: tracks(runs[v]) for v in runs}; base = links(T["rel"]); fn = [int(f["frame"]) for f in runs["rel"]]
    ver = lambda v, p, q: S.verdict(fn[p[0]], mk[v](*p), fn[q[0]], mk[v](*q))
    det = lambda v, p: runs[v][p[0]]["dets"][p[1]]
    ann = lambda v, p, q: "annotated" if det(v, p)["gt_obj"] is not None and det(v, q)["gt_obj"] is not None else "not annotated"
    rng = np.random.default_rng(1)
    # calibration of the full verdict (with the fallback) on annotated pairs, M2-like: same predicted type, gap > 3
    A = [(i, b, d) for i, f in enumerate(runs["m2"]) for b, d in enumerate(f["dets"]) if d["gt_obj"] is not None]
    for same in (True, False):
        L = [(x, y) for x in range(len(A)) for y in range(x + 1, len(A)) if A[y][0] - A[x][0] > 3 and A[x][2]["type"] == A[y][2]["type"] and (A[x][2]["gt_obj"] == A[y][2]["gt_obj"]) == same]
        for k in rng.permutation(len(L))[:150]:
            p, q = A[L[k][0]][:2], A[L[k][1]][:2]; R["calib2"].append(dict(scene=s, same=same, v=ver("m2", p, q)[0]))
    # links
    def add(kind, v, p, q):
        c, r = ver(v, p, q); g = (det(v, p)["gt_obj"], det(v, q)["gt_obj"])
        R["links"].append(dict(scene=s, kind=kind, run=v, p=p, q=q, gap=q[0] - p[0], type=det(v, q)["type"], ann=ann(v, p, q), v=c, score=r["score"], why=r["why"],
                               gt=None if None in g else g[0] == g[1], view=S.in_view(fn[p[0]], mk[v](*p), fn[q[0]])[0] if kind == "m1" else None))
    bl = sorted(base)
    for k in rng.permutation(len(bl))[:200]: add("waft", "rel", *bl[k])
    for p, q in sorted(links(T["m1"])):
        if det("m1", q)["src"] == "m1": add("m1", "m1", p, q)
    for v in ("m2", "m2s"):
        for p, q in sorted(links(T[v]) - base): add(v, v, p, q)
    # M1 opportunities: tracked at i-1, not at i. Was it really in view at i (>= half its surface, >= MIN_AREA px)?
    for v in ("rel", "m1"):
        for t, L in T[v].items():
            at = dict(L)
            for i, b in L:
                if i + 1 >= len(fn): continue
                got = i + 1 in at; m1 = got and det(v, (i + 1, at[i + 1]))["src"] == "m1"
                if got and not m1: continue
                sh, px = S.in_view(fn[i], mk[v](i, b), fn[i + 1])
                R["m1miss"].append(dict(scene=s, run=v, m1=m1, ann="annotated" if det(v, (i, b))["gt_obj"] is not None else "not annotated", view=None if sh is None else bool(sh >= .5 and px >= MIN_AREA),
                                        ok=ver(v, (i, b), (i + 1, at[i + 1]))[0] if m1 else None))
    # M2 opportunities: each new track; is there an earlier track (not in this frame, same type) that is the same thing in 3D?
    for v in ("rel", "m2", "m2s"):
        ty = {t: Counter(det(v, p)["type"] for p in L).most_common(1)[0][0] for t, L in T[v].items()}
        for t, L in T[v].items():
            q = L[0]; here = {d["track"] for d in runs[v][q[0]]["dets"]}; hit, unk, nc, other = False, False, 0, False
            for u, M in T[v].items():
                prev = [p for p in M if p[0] < q[0]]
                if u == t or u in here or not prev: continue
                st = ty[u] == det(v, q)["type"]; c = ver(v, prev[-1], q)[0]
                if st: nc += 1; hit |= c == "same"; unk |= c == "unknown"
                else: other |= c == "same"
            R["m2miss"].append(dict(scene=s, run=v, ann="annotated" if det(v, q)["gt_obj"] is not None else "not annotated", cands=nc, missed=hit, unk=unk, missed_othertype=other, type=det(v, q)["type"]))
    # M3 offline, same rule as sg_pipeline.relations
    for v, pk in (("rel", "v1"), ("m1", "v1"), ("rel", "v0"), ("m2", "v0"), ("m2s", "v0")):
        fr = runs[v]; vis = [{d["track"] for d in f["dets"] if d["kept"]} for f in fr]; st = defaultdict(list); at = {t: dict(L) for t, L in T[v].items()}
        for i, f in enumerate(fr):
            for k in {canon(*r) for r in f["rel"][pk]}: st[k].append(i)
        for k, F in st.items():
            if len(F) < MIN_STATED: continue
            x, p_, o = k; gaps = []
            for a, b in zip(F, F[1:]):
                g = range(a + 1, b)
                if g and all(not (x in vis[j] and o in vis[j]) for j in g):
                    vs = [ver(v, (a, at[t][a]), (b, at[t][b]))[0] for t in (x, o)]
                    gaps.append(dict(a=a, b=b, n=len(g), v="diff" if "diff" in vs else "unknown" if "unknown" in vs else "same"))
            mapd = all(any(det(v, p)["gt_obj"] is not None for p in T[v][t]) for t in (x, o))
            R["m3"].append(dict(scene=s, run=f"{v}:{pk}", key=list(map(str, k)), obs=len(F), gaps=gaps, ann="annotated" if mapd else "not annotated"))
    return R


def ci(rows, f, n=2000):
    by = defaultdict(list); [by[r["scene"]].append(r) for r in rows]; K = list(by); g = np.random.default_rng(0)
    num = np.array([[sum(f(r) for r in by[k]), len(by[k])] for k in K]); b = num[g.integers(0, len(K), (n, len(K)))].sum(1); x = b[:, 0] / np.maximum(b[:, 1], 1)
    t = num.sum(0); return f"{t[0] / t[1]:.3f} [{np.percentile(x, 2.5):.3f},{np.percentile(x, 97.5):.3f}] n={t[1]}"


if __name__ == "__main__":
    if sys.argv[1:] != ["print"]:
        with Pool(10) as p: Q = p.map(one, DEV, chunksize=1)
        for k in Q[0]: json.dump(sum((q[k] for q in Q), []), open(D3 / f"{k}.json", "w"), default=int)
    J = {k: json.load(open(D3 / f"{k}.json")) for k in ("calib2", "links", "m1miss", "m2miss", "m3")}
    print("CALIBRATION (annotated, same type, gap>3)")
    for same in (True, False): c = Counter(r["v"] for r in J["calib2"] if r["same"] == same); print("  truly", "same" if same else "diff", dict(c))
    print("\nLINKS: share correct among decided")
    for kind in ("waft", "m1", "m2", "m2s"):
        for a in ("annotated", "not annotated", None):
            L = [r for r in J["links"] if r["kind"] == kind and a in (None, r["ann"])]; d = [r for r in L if r["v"] != "unknown"]
            g = [r for r in L if r["gt"] is not None]
            print(f"  {kind:5s} {a or 'ALL':14s} links={len(L)} unknown={len(L) - len(d)} correct={ci(d, lambda r: r['v'] == 'same')}" + (f"  | by GT ids {ci(g, lambda r: bool(r['gt']))}" if g else ""))
    m = [r for r in J["links"] if r["kind"] == "m1" and r["v"] == "diff"]; print("  wrong M1 masks: object mostly out of view:", sum(r["view"] is not None and r["view"] < .25 for r in m), "of", len(m))
    for kind in ("m2", "m2s"):
        print(f"  {kind} by type:", {t: f"{sum(r['v'] == 'same' for r in L)}/{len(L)}" for t, _ in Counter(r["type"] for r in J["links"] if r["kind"] == kind).most_common(12) for L in [[r for r in J["links"] if r["kind"] == kind and r["type"] == t and r["v"] != "unknown"]]})
    print("\nM1 OPPORTUNITIES (lost between i-1 and i)")
    for v in ("rel", "m1"):
        for a in ("annotated", "not annotated", None):
            L = [r for r in J["m1miss"] if r["run"] == v and a in (None, r["ann"])]; w = [r for r in L if r["view"]]
            print(f"  {v:4s} {a or 'ALL':14s} lost={len(L)} no-depth={sum(r['view'] is None for r in L)} really in view={len(w)} recovered={sum(r['m1'] for r in w)} correctly={sum(r['ok'] == 'same' for r in w)}")
    print("\nNEW TRACKS that are really an earlier object")
    for v in ("rel", "m2", "m2s"):
        for a in ("annotated", "not annotated", None):
            L = [r for r in J["m2miss"] if r["run"] == v and a in (None, r["ann"])]
            print(f"  {v:4s} {a or 'ALL':14s} tracks={len(L)} same-type dup={sum(r['missed'] for r in L)} only under another type={sum(r['missed_othertype'] and not r['missed'] for r in L)} unsure={sum(r['unk'] and not r['missed'] for r in L)}")
    print("\nM3")
    for v in sorted({r["run"] for r in J["m3"]}):
        E = [r for r in J["m3"] if r["run"] == v]; G = [g for r in E for g in r["gaps"]]; c = Counter(g["v"] for g in G)
        print(f"  {v:7s} edges={len(E)} with a fill={sum(bool(r['gaps']) for r in E)} annotated={sum(bool(r['gaps']) and r['ann'] == 'annotated' for r in E)} gaps={len(G)} frames filled={sum(g['n'] for g in G)} stated={sum(r['obs'] for r in E)} gaps<=3={sum(g['n'] <= 3 for g in G)} endpoints {dict(c)}")
