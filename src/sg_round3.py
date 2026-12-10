"""Round 3 scoring (out/sg_exp/PLAN3.md). Arms, each a source of per-frame relation statements, voted with k >= K:
  rel:v0, rel:v1  dump.json of variant rel (same tracks)        m1:v1   dump.json of variant m1 (M1 recovery on)
  pass:mv2        rel_mv2.json (two-view calls, rel tracks)     pass:oracle  rel_oracle.json (GT masks and ids)
Metrics per scene, pooled: strict P, lenient P, R over covered pairs (as before), R_e2e = found GT pairs / GT pairs with both objects
visible in some sampled frame, relation calls. Paired bootstrap over scenes for B - A.
Usage: python sg_round3.py [--split dev|eval] [--k 2] [arm ...]   -> prints a table, writes out/sg_exp/round3_<split>.json"""
import json, sys
from collections import Counter, defaultdict
import numpy as np
from sn_common import OUT, DEV
import sg_relscore as RS
from pathlib import Path


def visible_pairs(G, dp):
    vis = {g for fr in dp["frames"] for g in fr["gt_objects"]}
    return {k for k in G.pairs if k[0] in vis and k[1] in vis}


def statements(scene, arm):
    """-> per-frame [(s, p, o)], id -> GT id (None if unmapped), covered GT ids, calls."""
    var, src = arm.split(":"); base = var.split("-")[1] if "-" in var else ("rel" if var == "pass" else var)
    D = OUT / "sg" / scene / base; var = "pass" if var.startswith("pass") else var; met = json.load(open(D / "metrics.json"))
    tg = {int(k): v for k, v in met.get("track_gt", {}).items()}
    if var == "pass":
        r = json.load(open(D / f"rel_{src}.json")); fr = r["frames"]; calls = r["calls"]
        if src == "oracle":
            dp = json.load(open(D / "dump.json")); vis = {g for f in dp["frames"] for g in f["gt_objects"]}
            return fr, (lambda t: t), vis, calls
        return fr, tg.get, set(tg.values()), calls
    dp = json.load(open(D / "dump.json"))
    fr = [f["rel"].get(src, []) for f in dp["frames"]]
    calls = met["vlm_calls"].get("relate" if src == "v0" else f"relate_{src}", 0)
    return fr, tg.get, set(tg.values()), calls


def score(scene, arm, k=2):
    G = RS.GT(scene); dp = json.load(open(OUT / "sg" / scene / "rel" / "dump.json"))
    fr, idm, covered, calls = statements(scene, arm)
    stated, said = defaultdict(set), defaultdict(Counter)
    for i, rs in enumerate(fr):
        for s, p, o in rs:
            key = RS.canon(s, p, o); stated[key].add(i); said[key][(s, p, o)] += 1
    pred, un, vd, kept = set(), 0, 0, 0
    for key, frs in stated.items():
        if len(frs) < k: continue
        s, p, o = said[key].most_common(1)[0][0]; kept += 1
        if p not in RS.SC: vd += 1; continue
        a, b = idm(s), idm(o)
        if a is None or b is None or a == b: un += 1; continue
        pred.add((a, p, b))
    row = RS.score_triples(G, pred, covered)
    row.update(scene=scene, unmapped=un, viewdep=vd, edges=kept, calls=calls, frames=len(fr), vis_pairs=len(visible_pairs(G, dp)))
    return row


def pool(rows):
    S = lambda key: sum(r[key] for r in rows)
    P = S("tp") / max(S("pred"), 1); R = S("found") / max(S("gt_pairs"), 1); Re = S("found") / max(S("vis_pairs"), 1)
    return dict(P=P, P_len=S("tp_len") / max(S("pred"), 1), R=R, R_e2e=Re, F1=2 * P * R / max(P + R, 1e-9), F1_e2e=2 * P * Re / max(P + Re, 1e-9),
                pred=S("pred"), found=S("found"), gt_pairs=S("gt_pairs"), vis_pairs=S("vis_pairs"), edges=S("edges"), unmapped=S("unmapped"),
                viewdep=S("viewdep"), calls_per_frame=S("calls") / max(S("frames"), 1), n=len(rows))


MET = ["P", "P_len", "R", "R_e2e", "F1", "F1_e2e"]


def boot(rows, n=4000, seed=0):
    rng = np.random.default_rng(seed); x = np.array([[pool([rows[j] for j in rng.integers(0, len(rows), len(rows))])[m] for m in MET] for _ in range(n)])
    lo, hi = np.percentile(x, [2.5, 97.5], 0); return {m: [round(float(l), 3), round(float(h), 3)] for m, l, h in zip(MET, lo, hi)}


def paired(A, B, n=4000, seed=0):
    """B - A over the scenes both have; 95% bootstrap over scenes."""
    sc = sorted(set(A) & set(B)); rng = np.random.default_rng(seed)
    f = lambda R_, S: np.array([pool([R_[s] for s in S])[m] for m in MET])
    d = np.array([f(B, S) - f(A, S) for S in ([sc[j] for j in rng.integers(0, len(sc), len(sc))] for _ in range(n))])
    obs = f(B, sc) - f(A, sc); lo, hi = np.percentile(d, [2.5, 97.5], 0)
    better = sum(pool([B[s]])["F1_e2e"] > pool([A[s]])["F1_e2e"] for s in sc); worse = sum(pool([B[s]])["F1_e2e"] < pool([A[s]])["F1_e2e"] for s in sc)
    return {m: [round(float(o), 3), round(float(l), 3), round(float(h), 3)] for m, o, l, h in zip(MET, obs, lo, hi)} | dict(n=len(sc), better=better, worse=worse)


def available(scenes, arm):
    var, src = arm.split(":"); out = []; base = var.split("-")[1] if "-" in var else ("rel" if var == "pass" else var)
    var = "pass" if var.startswith("pass") else var
    for s in scenes:
        D = OUT / "sg" / s / base
        if (D / "metrics.json").exists() and (D / ("dump.json" if var != "pass" else f"rel_{src}.json")).exists(): out.append(s)
    return out


def main():
    a = sys.argv[1:]; split = "dev"; K = 2
    if "--split" in a: i = a.index("--split"); split = a[i + 1]; del a[i:i + 2]
    if "--k" in a: i = a.index("--k"); K = int(a[i + 1]); del a[i:i + 2]
    scenes = DEV if split == "dev" else [l.strip() for l in open(Path(__file__).parent.parent / "splits/eval.txt") if l.strip()]
    arms = a or ["rel:v0", "rel:v1", "m1:v1", "pass-m1:mv2", "pass:oracle"]
    rows = {arm: {s: score(s, arm, K) for s in available(scenes, arm)} for arm in arms}
    res = dict(split=split, k=K, arms={}, diffs={})
    print(f"{'arm':12} {'n':>3} {'P':>6} {'P_len':>6} {'R':>6} {'R_e2e':>6} {'F1':>6} {'F1e2e':>6} {'pred':>5} {'found':>5} {'vis':>5} {'calls/f':>7}")
    for arm, r in rows.items():
        if not r: print(arm, "no scenes"); continue
        p = pool(list(r.values())); res["arms"][arm] = p | dict(ci=boot(list(r.values())), scenes=sorted(r))
        print(f"{arm:12} {p['n']:3d} {p['P']:6.3f} {p['P_len']:6.3f} {p['R']:6.3f} {p['R_e2e']:6.3f} {p['F1']:6.3f} {p['F1_e2e']:6.3f} {p['pred']:5d} {p['found']:5d} {p['vis_pairs']:5d} {p['calls_per_frame']:7.2f}")
    for A, B in [("rel:v0", "rel:v1"), ("rel:v1", "m1:v1"), ("rel:v1", "pass:mv2"), ("m1:v1", "pass-m1:mv2"), ("rel:v1", "pass:oracle"), ("rel:v0", "m1:v1")]:
        if rows.get(A) and rows.get(B) and set(rows[A]) & set(rows[B]):
            d = paired(rows[A], rows[B]); res["diffs"][f"{B} - {A}"] = d
            print(f"{B} - {A} (n={d['n']}, better {d['better']}, worse {d['worse']}): " + ", ".join(f"{m} {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]" for m, v in d.items() if m in MET))
    json.dump(res, open(OUT / "sg_exp" / f"round3_{split}_k{K}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
