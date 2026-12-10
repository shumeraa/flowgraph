"""Score scene-graph relations against GT relations from 3D (sg_gtrel.py; v2 in out/sg_gt2 by default, v1 in out/sg_gt).
Tracks map to GT instances through metrics.json['track_gt'] (majority of per-frame IoU>0.5 matches); split tracks merge.
Scored: on, under, inside, next to. front/behind are view-dependent: counted, not scored. Edges with an unmapped end are counted apart.
  precision : predicted (a, rel, b), deduplicated after mapping, is in the GT set of that ordered pair ('next to' symmetric).
  lenient P : also counts 'next to' between objects whose footprint boxes are < LENIENT m apart (GT uses 0.5 m).
  recall    : GT pairs (any scored relation) whose two objects are both covered by a track, with at least one correct prediction.
Two sources of predictions:
  graph     : the edges of scene_graph.json (what the pipeline output).
  dump      : the raw per-frame statements of dump.json (sg_pipeline.py --dump) for one prompt, voted here with a rule
              (k = min frames stated; share = min stated / co-visible frames; oracle = vote over GT-object pairs instead of track pairs).
Pooled over scenes; 95% CI from a bootstrap over scenes.
Usage: python sg_relscore.py [variant ...] [--gt sg_gt]     (graph mode, table)"""
import json, sys
from collections import Counter, defaultdict
import numpy as np
from sn_common import OUT

SC = {"on", "under", "inside", "next to"}
VERT = {"on", "under", "inside"}
LENIENT = 1.0


def nkey(s, r, o): return (min(s, o), r, max(s, o)) if r == "next to" else (s, r, o)


def canon(s, p, o):
    """Same as sg_pipeline.canon: one key per fact for voting."""
    if p == "next to": return (min(s, o), p, max(s, o))
    if p == "behind": return (o, "in front of", s)
    return (s, p, o)


class GT:
    def __init__(self, scene, gtdir="sg_gt2"):
        g = json.load(open(OUT / gtdir / f"{scene}.json")); self.obj = g["objects"]
        self.acc = {nkey(*r) for r in map(tuple, g["relations"])}
        self.pairs = defaultdict(set)
        for s, r, o in self.acc: self.pairs[(min(s, o), max(s, o))].add(r)

    def gap(self, a, b):
        A, B = self.obj.get(str(a)), self.obj.get(str(b))
        if not A or not B: return 9.0
        la, ha, lb, hb = [np.array(x) for x in (A["lo"], A["hi"], B["lo"], B["hi"])]
        return float(np.hypot(max(la[0] - hb[0], lb[0] - ha[0], 0), max(la[1] - hb[1], lb[1] - ha[1], 0)))


def score_triples(G, pred, covered):
    """pred: set of (gt a, rel, gt b) (scored relations only). covered: GT ids that some track maps to."""
    pred = {nkey(*p) for p in pred}
    tp = {p for p in pred if p in G.acc}
    len_ok = {p for p in pred if p in G.acc or (p[1] == "next to" and G.gap(p[0], p[2]) < LENIENT)}
    gpairs = {k: v for k, v in G.pairs.items() if k[0] in covered and k[1] in covered}
    found = {k for k in gpairs if any((min(p[0], p[2]), max(p[0], p[2])) == k for p in tp)}
    out = dict(pred=len(pred), tp=len(tp), tp_len=len(len_ok), gt_pairs=len(gpairs), found=len(found), gt_pairs_all=len(G.pairs))
    for cls, rels in (("nt", {"next to"}), ("vert", VERT)):
        pc = {p for p in pred if p[1] in rels}; gc = {k for k, v in gpairs.items() if (v & rels) and (cls == "vert" or not v & VERT)}
        out[cls] = [len(pc), len(pc & tp), len(gc), len(gc & found)]
    return out


def graph_pred(scene, variant):
    D = OUT / "sg" / scene / variant; met = json.load(open(D / "metrics.json")); g = json.load(open(D / "scene_graph.json"))
    tg = {int(k): v for k, v in met.get("track_gt", {}).items()}; pred, un, vd = set(), 0, 0
    for e in g["edges"]:
        if e["relation"] not in SC: vd += 1; continue
        a, b = tg.get(e["source"]), tg.get(e["target"])
        if a is None or b is None or a == b: un += 1; continue
        pred.add((a, e["relation"], b))
    return pred, set(tg.values()), dict(unmapped=un, viewdep=vd, edges=len(g["edges"]))


def dump_pred(scene, variant, prompt="v0", k=2, share=0.0, oracle=False):
    """Vote the raw statements of dump.json. Track pair (as the pipeline) or, with oracle, GT-object pair from per-frame matches."""
    D = OUT / "sg" / scene / variant; met = json.load(open(D / "metrics.json")); dp = json.load(open(D / "dump.json"))
    tg = {int(k): v for k, v in met.get("track_gt", {}).items()}
    stated, said, covis = defaultdict(set), defaultdict(Counter), Counter()
    for i, fr in enumerate(dp["frames"]):
        if oracle: ids = {d["track"]: d["gt_obj"] for d in fr["dets"] if d["kept"]}   # this frame's own GT match of each tagged object
        else: ids = {d["track"]: d["track"] for d in fr["dets"] if d["kept"]}
        here = sorted({v for v in ids.values() if v is not None})
        for x in range(len(here)):
            for y in range(x + 1, len(here)): covis[(here[x], here[y])] += 1
        for s, p, o in fr["rel"].get(prompt, []):
            a, b = ids.get(s), ids.get(o)
            if a is None or b is None or a == b: continue
            key = canon(a, p, b); stated[key].add(i); said[key][(a, p, b)] += 1
    pred, un, vd, kept = set(), 0, 0, 0
    for key, frs in stated.items():
        c = covis[(min(key[0], key[2]), max(key[0], key[2]))]
        if len(frs) < k or (share and len(frs) / max(c, 1) < share): continue
        s, p, o = said[key].most_common(1)[0][0]; kept += 1
        if p not in SC: vd += 1; continue
        a, b = (s, o) if oracle else (tg.get(s), tg.get(o))
        if a is None or b is None or a == b: un += 1; continue
        pred.add((a, p, b))
    return pred, set(tg.values()), dict(unmapped=un, viewdep=vd, edges=kept)


def pool(rows):
    S = lambda k: sum(r[k] for r in rows)
    P = S("tp") / max(S("pred"), 1); R = S("found") / max(S("gt_pairs"), 1)
    nt = [sum(r["nt"][j] for r in rows) for j in range(4)]; vt = [sum(r["vert"][j] for r in rows) for j in range(4)]
    return dict(scenes=len(rows), pred=S("pred"), P=P, P_len=S("tp_len") / max(S("pred"), 1), R=R, F1=2 * P * R / max(P + R, 1e-9),
                found=S("found"), gt_pairs=S("gt_pairs"), unmapped=S("unmapped"), viewdep=S("viewdep"), edges=S("edges"),
                nt_P=nt[1] / max(nt[0], 1), nt_R=nt[3] / max(nt[2], 1), vert_P=vt[1] / max(vt[0], 1), vert_R=vt[3] / max(vt[2], 1), nt=nt, vert=vt)


def boot(rows, n=2000, seed=0):
    rng = np.random.default_rng(seed); Ps, Rs = [], []
    for _ in range(n):
        s = [rows[j] for j in rng.integers(0, len(rows), len(rows))]; p = pool(s); Ps.append(p["P"]); Rs.append(p["R"])
    return np.percentile(Ps, [2.5, 97.5]).round(2).tolist(), np.percentile(Rs, [2.5, 97.5]).round(2).tolist()


def run(scenes, variant, gtdir="sg_gt2", mode="graph", **kw):
    rows = []
    for s in scenes:
        if not (OUT / "sg" / s / variant / "metrics.json").exists(): continue
        pred, cov, extra = graph_pred(s, variant) if mode == "graph" else dump_pred(s, variant, **kw)
        r = score_triples(GT(s, gtdir), pred, cov); r.update(extra, scene=s); rows.append(r)
    return rows


def fmt(name, rows):
    p = pool(rows); ci = boot(rows) if len(rows) > 2 else ([None] * 2, [None] * 2)
    return (f"{name:28} {p['scenes']:>3} {p['pred']:>5} {p['P']:>6.2f} {str(ci[0]):>12} {p['P_len']:>6.2f} {p['R']:>6.2f} {str(ci[1]):>12} {p['F1']:>5.2f}"
            f" {p['found']:>4}/{p['gt_pairs']:<4} | nt P {p['nt_P']:.2f} R {p['nt_R']:.2f} | vert P {p['vert_P']:.2f} R {p['vert_R']:.2f} ({p['vert'][0]} pred, {p['vert'][2]} gt)"
            f" | unmapped {p['unmapped']} f/b {p['viewdep']}")


HEAD = f"{'variant':28} {'sc':>3} {'pred':>5} {'P':>6} {'P 95% CI':>12} {'P len':>6} {'R':>6} {'R 95% CI':>12} {'F1':>5} {'found':>9}"


def main():
    argv = sys.argv[1:]; gtdir = "sg_gt2"
    if "--gt" in argv: k = argv.index("--gt"); gtdir = argv[k + 1]; argv = argv[:k] + argv[k + 2:]
    args = argv
    scenes = sorted(p.name for p in (OUT / "sg").iterdir() if p.is_dir()); variants = args or ["baseline", "gap8", "no-m1", "no-m2", "full"]
    print("GT:", gtdir); print(HEAD)
    allrows = []
    for v in variants:
        rows = run(scenes, v, gtdir); allrows += [dict(r, variant=v) for r in rows]
        if rows: print(fmt(v, rows))
    (OUT / "sg_exp").mkdir(exist_ok=True); json.dump(allrows, open(OUT / "sg_exp" / f"rel_scores_{gtdir}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
