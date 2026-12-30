"""Score the object IDs of perm.py against ScanNet's instance IDs (constant over a scene). Only annotated objects count: labelled, not wall /
floor / ceiling. A detection belongs to a GT object if their IoU > 0.5 (>= MIN_AREA visible px; the best detection per object and
frame). Detections that match no GT object are ignored.
Return: a GT object is in view (>= MIN_AREA px), then out of view (< AWAY_PX) for >= 1 frame, then in view again. It is scored if the object
was detected before it left and after it came back; the first detection after the return is judged:
  correct  its ID is one that belonged to this object before          wrong  its ID belonged to another GT object
  new      its ID did not exist before the object left                unclear  an older ID that was never on a matched detection
Time away = last detection before -> first detection after, in frames of 0.5 s.
Purity (strict, new for ScanNet++): every detection of an ID counts, not only those matching an annotated object. A detection's object =
the GT instance (walls too) with most of its pixels, if at least half of its pixels have GT; the ID's purity = share of its detections on
its most common object. This also sees an ID that drifts onto objects ScanNet left unannotated.
Pick rule on ScanNet++: fewest IDs per object among arms with strict purity >= PURITY_MIN.
IDF1 = best one-to-one assignment of IDs to GT objects, share of matched detections it explains. IDs/object and purity use IDs seen in >= 2
frames, as in the pipeline. The DINOv2 threshold is the one with the best IDF1 on the dev scenes.
95% CIs: bootstrap over scenes, paired.    Usage: python perm_score.py [--partial] [--select]  (--select: ScanNet++ selection scenes)"""
import csv, json, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np, cv2
from scipy.optimize import linear_sum_assignment
from perm import DEV, EVAL, HERE, H, OUT, THRS, W, vs
from sg_pipeline import red_box
from sn_common import MIN_AREA, NYU40, REPLICA, SPP, STRUCT, frames_of, gt, gt_ignore, rgb

cv2.setNumThreads(1)
SPLIT = "select" if "--select" in sys.argv else "test"
RES = HERE / ("results_replica" if REPLICA else f"results_spp_{SPLIT}" if SPP else "results"); AWAY_PX = 150; NBOOT = 10000; PURITY_MIN = 0.95
BUCKETS = [("all", 1, 10**9), ("up to 1.5 s", 1, 3), ("2 to 4 s", 4, 8), ("over 4 s", 9, 10**9)]
OUTCOMES = ["correct", "new", "wrong", "unclear"]
TITLE = dict(waft="WAFT only", m2="M2", gap8="Longer WAFT gap", dino="DINOv2 matching", dino_vlm="DINOv2 + VLM")


def gt_match(s):
    """-> per frame {gt id: visible px} and {gt id: (detection, IoU)}, class per gt id; cached in out/<scene>/gt.json"""
    p = OUT / s / "gt.json"
    if not p.exists():
        nm = json.load(open(OUT / s / "dets.json")); M = np.load(OUT / s / "dets.npz")["masks"]; k = 0; fr = []; cl = defaultdict(Counter)
        for f, d in zip(frames_of(s), nm):
            ins, info = gt(s, f); flat = ins.reshape(-1); best = {}; major = {}; ign = gt_ignore(s, f).reshape(-1)
            objs = {g: a for g, (c, a) in info.items() if c > 0 and c not in STRUCT}
            for g in objs: cl[g][info[g][0]] += 1
            for j in range(len(d)):
                m = np.unpackbits(M[k + j])[:H * W].astype(bool); cnt = np.bincount(flat[m]); ar = int(m.sum())
                jc = cnt.copy(); jc[0] = 0
                if ar and (~ign[m]).mean() >= 0.5 and jc.any(): major[j] = int(jc.argmax())   # object holding most of the detection
                for g in np.nonzero(cnt)[0].tolist():
                    if objs.get(g, 0) < MIN_AREA: continue
                    v = cnt[g] / (ar + objs[g] - cnt[g])
                    if v > 0.5 and v > best.get(g, (0, 0))[1]: best[g] = (j, round(float(v), 4))
            k += len(d); fr.append(dict(area=objs, best=best, major=major))
        json.dump(dict(frames=fr, cls={g: NYU40[c.most_common(1)[0][0] - 1] for g, c in cl.items()}), open(p, "w"))
    r = json.load(open(p))
    fr = [({int(g): a for g, a in f["area"].items()}, {int(g): b[0] for g, b in f["best"].items()}) for f in r["frames"]]
    majors = [{int(j): g for j, g in f["major"].items()} if "major" in f else None for f in r["frames"]]   # None: gt.json from before the strict purity
    return fr, {int(g): c for g, c in r["cls"].items()}, majors


def find_returns(fr):
    """[(gt, last frame detected before leaving, first frame detected after the return, frame it left)], number of returns that cannot be scored"""
    out, lost = [], 0
    for g in sorted({g for a, _ in fr for g in a}):
        seen, left = False, None; last = None; pend = None            # last = last detection; pend = open return (last detection before it, frame it left)
        for i, (area, best) in enumerate(fr):
            a = area.get(g, 0)
            if a >= MIN_AREA:
                if left is not None:                                   # it is back
                    if last is None: lost += 1
                    else: pend = (last, left)
                    left = None
                seen = True
                if g in best:
                    if pend: out.append((g, pend[0], i, pend[1])); pend = None
                    last = i
            elif a < AWAY_PX and seen and left is None:
                left = i
                if pend: lost += 1; pend = None                        # left again without being detected
        lost += pend is not None
    return out, lost


def judge(ids, fr, ev):
    """outcome of a return for one arm. ids[i][b] = ID of detection b in frame i"""
    g, i0, j, left = ev; T = ids[j][fr[j][1][g]]
    own = Counter(h for i in range(j) for h, b in fr[i][1].items() if ids[i][b] == T)
    if own: return "correct" if own.most_common(1)[0][0] == g else "wrong"
    return "new" if not any(T in ids[i] for i in range(left)) else "unclear"


def id_stats(ids, fr):
    """[matched detections, IDF1 hits, covered objects, (ID, object) pairs, majority votes, votes]; the last four for IDs seen >= 2 times"""
    C = Counter((g, ids[i][b]) for i, (_, best) in enumerate(fr) for g, b in best.items())
    gs, ts = sorted({g for g, _ in C}), sorted({t for _, t in C}); M = np.zeros((len(gs), len(ts))); seen = Counter(t for f in ids for t in f)
    for (g, t), c in C.items(): M[gs.index(g), ts.index(t)] = c
    hit = M[linear_sum_assignment(-M)].sum() if C else 0; own = set(); maj = tot = n = 0
    for k, t in enumerate(ts):
        if seen[t] < 2: continue
        own.add(int(M[:, k].argmax())); n += 1; maj += M[:, k].max(); tot += M[:, k].sum()
    return [M.sum(), hit, len(own), n, maj, tot]


def strict_purity(ids, majors):
    """[majority votes, votes] over IDs seen >= 2 times, every detection with a majority GT object counts (nan if not recorded)"""
    if any(m is None for m in majors): return [np.nan, np.nan]
    seen = Counter(t for f in ids for t in f); V = defaultdict(Counter)
    for i, mj in enumerate(majors):
        for j, g in mj.items():
            if seen[ids[i][j]] >= 2: V[ids[i][j]][g] += 1
    return [sum(c.most_common(1)[0][1] for c in V.values()), sum(sum(c.values()) for c in V.values())]


def score_scene(s):
    P = json.load(open(OUT / s / "pred.json")); fr, cls, majors = gt_match(s); evs, lost = find_returns(fr); rows = []
    for a, ids in P["ids"].items():
        for ev in evs:
            g, i0, j, left = ev
            rows.append(dict(scene=s, gt_id=g, gt_class=cls[g], last_frame=i0, return_frame=j, frames_away=j - i0, arm=a, outcome=judge(ids, fr, ev)))
    return s, rows, {a: id_stats(ids, fr) + strict_purity(ids, majors) for a, ids in P["ids"].items()}, dict(lost=lost, frames=P["frames"], calls=P["calls"])


def metrics(x):
    """sums (..., 6 + 4 per bucket) -> dict of rates"""
    with np.errstate(invalid="ignore", divide="ignore"):
        d = dict(idf1=x[..., 1] / x[..., 0], ids_per_object=x[..., 3] / x[..., 2], purity=x[..., 4] / x[..., 5], purity_strict=x[..., -2] / x[..., -1])
        for k, (b, _, _) in enumerate(BUCKETS):
            y = x[..., 6 + 4 * k:10 + 4 * k]; n = y.sum(-1)
            for q, o in enumerate(OUTCOMES): d[f"{o}|{b}"] = y[..., q] / n
    return d


def ci(v): return [float(q) for q in np.nanpercentile(v, [2.5, 97.5])] if np.isfinite(v).any() else [float("nan")] * 2


def examples(rows, arms, n=40):
    """random returns: the object when last detected, the object when it came back, and each arm's outcome"""
    d = RES / "examples"; d.mkdir(parents=True, exist_ok=True); by = defaultdict(dict)
    for r in rows: by[r["scene"], r["gt_id"], r["last_frame"], r["return_frame"]][r["arm"]] = r
    keys = sorted(by); pick = np.random.default_rng(1).permutation(len(keys))[:n]
    for k in pick:
        s, g, i, j = keys[k]; ev = by[keys[k]]; f = frames_of(s); pan = []
        for q, t in ((i, "last seen"), (j, "back")): pan.append(np.array(red_box(rgb(s, f[q]), gt(s, f[q])[0] == g, f"{t}: {ev['m2']['gt_class']}, {q / 2:.1f} s")))
        bar = np.zeros((36, 2 * W, 3), np.uint8)
        for q, a in enumerate(arms):
            o = ev[a]["outcome"]; c = (90, 230, 90) if o == "correct" else (255, 90, 90) if o == "wrong" else (255, 220, 60)
            cv2.putText(bar, f"{TITLE['dino' if a.startswith('dino_') and a != 'dino_vlm' else a]}: {o}", (6 + q * 256, 23), 0, 0.5, c, 1)
        cv2.imwrite(str(d / f"{s}_obj{g}_{i}_{j}.jpg"), np.concatenate([np.concatenate(pan, 1), bar])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    part = "--partial" in sys.argv; dev, ev = [s for s in DEV if vs.done(s)], [s for s in EVAL if vs.done(s)]
    if SPLIT == "select": ev = dev                                         # ScanNet++ selection scenes: every arm ran there; pick the winner
    if not part and len(dev) + len(ev) < len(DEV) + len(EVAL): sys.exit(f"only {len(dev)}/{len(DEV)} dev and {len(ev)}/{len(EVAL)} eval scenes done (use --partial)")
    with ProcessPoolExecutor(8) as ex: R = {r[0]: r[1:] for r in ex.map(score_scene, dev + ev)}
    RES.mkdir(exist_ok=True); tune = {}
    for t in THRS:
        x = np.sum([R[s][1][f"dino_{t}"] for s in dev], 0) if dev else np.ones(8); tune[t] = float(x[1] / x[0])
    thr = max(tune, key=tune.get) if dev else 60                              # Replica: no tuning scenes, use the ScanNet dev pick (0.60)
    arms = ["waft", "m2", "gap8", f"dino_{thr}", "dino_vlm"]; name = {a: TITLE["dino" if a == f"dino_{thr}" else a] for a in arms}
    rows = [r for s in ev for r in R[s][0] if r["arm"] in arms]
    with open(RES / "returns.csv", "w", newline="") as f: w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    S = {a: np.zeros((len(ev), 6 + 4 * len(BUCKETS) + 2)) for a in arms}; ix = {s: k for k, s in enumerate(ev)}
    for a in arms:
        for s in ev: S[a][ix[s], :6] = R[s][1][a][:6]; S[a][ix[s], -2:] = R[s][1][a][6:]
    for r in rows:
        for k, (_, lo, hi) in enumerate(BUCKETS):
            if lo <= r["frames_away"] <= hi: S[r["arm"]][ix[r["scene"]], 6 + 4 * k + OUTCOMES.index(r["outcome"])] += 1
    wts = np.random.default_rng(0).multinomial(len(ev), np.ones(len(ev)) / len(ev), NBOOT).astype(float)
    P = {a: metrics(S[a].sum(0)) for a in arms}; B = {a: metrics(wts @ S[a]) for a in arms}; ms = list(P["waft"])
    V = {a: {m: dict(value=float(P[a][m]), ci=ci(B[a][m])) for m in ms} for a in arms}
    D = {f"{a} - {b}": {m: dict(value=float(P[a][m] - P[b][m]), ci=ci(B[a][m] - B[b][m])) for m in ms} for b in ("waft", "m2") for a in arms if a != b}
    nf = sum(R[s][2]["frames"] for s in ev); calls = {a: sum(R[s][2]["calls"][a] for s in ev) / nf for a in arms}
    nret = [int(S["waft"][:, 6 + 4 * k:10 + 4 * k].sum()) for k in range(len(BUCKETS))]; lost = sum(R[s][2]["lost"] for s in ev)
    ok = [a for a in arms if V[a]["purity_strict"]["value"] >= PURITY_MIN]; pick = min(ok, key=lambda a: V[a]["ids_per_object"]["value"]) if ok else None
    json.dump(dict(pick=pick, purity_min=PURITY_MIN, eval_scenes=len(ev), dev_scenes=len(dev), frames=nf, returns=dict(zip([b[0] for b in BUCKETS], nret)), returns_not_scored=lost, threshold=thr / 100,
                   dev_idf1_by_threshold=tune, values=V, differences=D, calls_per_frame=calls, sums={a: S[a].sum(0).tolist() for a in arms}), open(RES / "results.json", "w"), indent=1)

    def pc(d, sg=""): return f"{100 * d['value']:{sg}.1f} [{100 * d['ci'][0]:{sg}.1f}, {100 * d['ci'][1]:{sg}.1f}]"
    def nu(d, sg=""): return f"{d['value']:{sg}.2f} [{d['ci'][0]:{sg}.2f}, {d['ci'][1]:{sg}.2f}]"
    def table(head, body): return ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"] + ["| " + " | ".join(b) + " |" for b in body] + [""]
    L = [f"# Object permanence eval: {len(ev)} scenes, {nf} frames, {nret[0]} returns", "",
         f"95% CI in brackets (bootstrap over scenes). {lost} more returns could not be scored because VLM + SAM missed the object before or after. "
         f"DINOv2 threshold {thr / 100:.2f}, picked on {len(dev)} dev scenes. Only annotated {'Replica' if REPLICA else 'ScanNet'} objects count.", "", "## Returns (percent)", ""]
    L += table(["Arm", "Correct", "New ID", "Wrong object's ID", "Unclear"], [[name[a]] + [pc(V[a][f"{o}|all"]) for o in OUTCOMES] for a in arms])
    L += ["## Correct returns by time away (percent)", ""]
    L += table(["Arm"] + [f"{b[0]} (n={n})" for b, n in zip(BUCKETS[1:], nret[1:])], [[name[a]] + [pc(V[a][f"correct|{b[0]}"]) for b in BUCKETS[1:]] for a in arms])
    L += ["## Wrong object's ID by time away (percent)", ""]
    L += table(["Arm"] + [b[0] for b in BUCKETS[1:]], [[name[a]] + [pc(V[a][f"wrong|{b[0]}"]) for b in BUCKETS[1:]] for a in arms])
    L += ["## Identity over all frames", ""]
    L += table(["Arm", "IDF1 %", "IDs per object", "Purity %", "Purity, every detection %", "Re-ID VLM calls/frame"],
               [[name[a], pc(V[a]["idf1"]), nu(V[a]["ids_per_object"]), pc(V[a]["purity"]), pc(V[a]["purity_strict"]), f"{calls[a]:.2f}"] for a in arms])
    L += [f"Pick rule: fewest IDs per object among arms with purity (every detection) >= {PURITY_MIN:.0%}: **{name[pick] if pick else 'none qualifies'}**.", ""]
    for b in ("m2", "waft"):
        L += [f"## Difference from {name[b]} (points)", ""]
        L += table(["Arm", "Correct returns", "Wrong returns", "IDF1", "IDs per object", "Purity"],
                   [[name[a]] + [pc(x["correct|all"], "+"), pc(x["wrong|all"], "+"), pc(x["idf1"], "+"), nu(x["ids_per_object"], "+"), pc(x["purity"], "+")] for a in arms if a != b for x in [D[f"{a} - {b}"]]])
    (RES / "results.md").write_text("\n".join(L) + "\n"); print("\n".join(L)); examples(rows, arms)


if __name__ == "__main__": main()
