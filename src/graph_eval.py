"""Stage 3 grade (used on Replica): score the scene graphs of graph_run.py against the rendered GT, with the old rule and a strict rule.
  python graph_eval.py [name ...] [--gt=sg_gt3] [--out=NAME]   (default: base combined; the first is the reference for the paired CIs)
Old rule (as sg_graph_eval.py on ScanNet): only edges whose two ends map to different annotated objects are scored; the rest is "unscorable".
Strict rule: an end that maps to no annotated object still counts, and the edge is wrong, unless that end is not judgeable:
  - its track lies mostly on pixels without GT (sn_common.gt_ignore: unannotated, no surface, anonymized), or
  - its track is a wall / floor / ceiling (GT relations leave them out).
  Both ends on the same GT object is wrong too (an object related to itself).
Track -> object, strict: each mask's object = the GT instance (walls too) with most of its pixels, if >= half of its pixels have GT; the
track's object = the most common one. Strict purity = share of a track's masks on that object (every mask, not only IoU > 0.5 matches).
Metrics per pipeline, pooled over scenes: objects found, IDs per object, purity (old / strict), relation precision (old / strict),
relation recall, unscorable share (old) and not-judged share (strict). 95% CIs: paired bootstrap over scenes vs the first pipeline.
Group (lenient) precision, reported next to the others: a mask may mean a bigger "object" than the annotation (island = countertop + cabinet).
In the frames where a relation was stated, if a track's object plus the objects >= 80% inside its mask together match the mask (IoU > 0.5),
and the track's object itself fills >= 10% of it, any of them that fills >= 10% of the mask may stand in
for the track's object (without the 10% floor a wall plug inside a countertop mask stood in for the countertop). Same scored edges; only right/wrong can change (wrong -> right). Recall is unchanged.
Writes $FLOWGRAPH_DATA/<dataset>/out/graphs/NAME.json and NAME.md (NAME = graph_eval)."""
import json, os, sys
from functools import lru_cache
from collections import Counter, defaultdict
import numpy as np

import sg_relscore as RS
from sn_common import DATASET, EVAL, H, OUT, STRUCT, W, gt, gt_ignore, spp_objects

R = OUT / "graphs"
gt, gt_ignore = lru_cache(maxsize=None)(gt), lru_cache(maxsize=None)(gt_ignore)    # 25 pipelines read the same frames (never modified)
STRUCT_NAMES = {"wall", "floor", "ceiling"}


def strict_tracks(D, dp, scene):
    """-> {track: (object or None, purity votes (majority, all), share of masks not judgeable)} for kept tracks"""
    z = np.load(D / "masks.npz"); votes, nj = defaultdict(Counter), Counter(); n = Counter()
    for i, f in enumerate(dp["frames"]):
        dets = [(b, d) for b, d in enumerate(f["dets"]) if d["kept"]]
        if not dets: continue
        ins, _ = gt(scene, int(f["frame"])); flat = ins.reshape(-1); ign = gt_ignore(scene, int(f["frame"])).reshape(-1)
        for b, d in dets:
            m = np.unpackbits(z[f"{i}_{b}"])[:H * W].astype(bool); t = d["track"]; n[t] += 1
            if not m.any() or (~ign[m]).mean() < 0.5: nj[t] += 1; continue
            c = np.bincount(flat[m & ~ign]); c[0] = 0
            if c.any(): votes[t][int(c.argmax())] += 1
            else: nj[t] += 1
    return {t: ((votes[t].most_common(1)[0][0] if votes[t] else None), (votes[t].most_common(1)[0][1] if votes[t] else 0, sum(votes[t].values())),
                nj[t] / n[t]) for t in n}


def group_extras(D, dp, g, tg, scene):
    """-> {(edge index, track): objects that may stand in for the track's object, from the frames where the edge was stated}"""
    z = np.load(D / "masks.npz"); cache = {}
    def extras(i, t):
        if (i, t) not in cache:
            f = dp["frames"][i]; assert int(f["frame"]) == i
            ins, info = gt(scene, i); flat = ins.reshape(-1); area = np.bincount(flat); out = set()
            for b, d in enumerate(f["dets"]):
                if not d["kept"] or d["track"] != t: continue
                m = np.unpackbits(z[f"{i}_{b}"])[:H * W].astype(bool); c = np.bincount(flat[m], minlength=len(area))
                group = {o for o, (nyu, a) in info.items() if o and nyu > 0 and nyu not in STRUCT and a >= 300 and c[o] / area[o] >= 0.8}
                if tg[t] >= len(c) or c[tg[t]] < 0.1 * m.sum(): continue          # the track's own object must be part of what the mask shows
                group.add(tg[t])
                if len(group) < 2: continue
                inter = sum(c[o] for o in group)
                if inter / (m.sum() + sum(area[o] for o in group) - inter) > 0.5: out |= {o for o in group - {tg[t]} if c[o] >= 0.1 * m.sum()}
            cache[i, t] = out
        return cache[i, t]
    return {(k, t): set().union(*[extras(i, t) for i in e["observed"]]) for k, e in enumerate(g["edges"])
            for t in (e["source"], e["target"]) if t in tg}


def scene_row(name, scene, gtdir="sg_gt2"):
    D = R / name / scene; met = json.load(open(D / "metrics.json")); dp = json.load(open(D / "dump.json")); g = json.load(open(D / "scene_graph.json"))
    G = RS.GT(scene, gtdir); tg = {int(k): v for k, v in met["track_gt"].items()}; OBJ = spp_objects(scene)
    nfr = Counter(o for f in dp["frames"] for o in set(f["gt_objects"])); objs = {o for o, k in nfr.items() if k >= 2}
    covis = {(min(a, b), max(a, b)) for f in dp["frames"] for a in f["gt_objects"] for b in f["gt_objects"] if a != b}
    per = Counter(tg.values()); ty = {v["id"]: v["type"] for v in g["vertices"]}
    ST = strict_tracks(D, dp, scene)
    def is_struct(t):                                                    # named wall/floor/ceiling, or lies mostly on one
        o = ST.get(t, (None,))[0]
        return ty.get(t) in STRUCT_NAMES or (o is not None and OBJ.get(o, {}).get("nyu") in STRUCT)
    def judged(t): return ST.get(t, (None, (0, 0), 1.0))[2] < 0.5 and not is_struct(t)
    pred, unsc, struct = set(), 0, 0; s_wrong, s_nj = 0, 0; grouped = set(); EX = group_extras(D, dp, g, tg, scene)
    for k, e in enumerate(g["edges"]):
        s, o = e["source"], e["target"]; a, b = tg.get(s), tg.get(o)
        if a is None or b is None or a == b:
            unsc += 1; struct += (a is None and ty[s] in STRUCT_NAMES) or (b is None and ty[o] in STRUCT_NAMES)
            if (a is None and not judged(s)) or (b is None and not judged(o)): s_nj += 1
            else: s_wrong += 1                                       # end on a real, annotated-but-unmatched object, or both on one object
            continue
        key = RS.nkey(a, e["relation"], b); pred.add(key)
        if any(x != y and RS.nkey(x, e["relation"], y) in G.acc for x in ({a} | EX[k, s]) - {b} for y in ({b} | EX[k, o]) - {a}): grouped.add(key)
    tp = {p for p in pred if p in G.acc}; gpairs = {k for k in G.pairs if k in covis}
    found = {k for k in gpairs if any((min(p[0], p[2]), max(p[0], p[2])) == k for p in tp)}
    pv = [ST[t][1] for t in ST if t in ty]
    return dict(scene=scene, objs=len(objs), objs_found=len(objs & set(per)), tracks_found=sum(per.values()), gt_found=len(per),
                purity_num=met["track_purity"], spur_maj=sum(v[0] for v in pv), spur_all=sum(v[1] for v in pv),
                tracks_kept=met["ids_kept"], edges=len(g["edges"]), unscorable=unsc, struct=struct, pred=len(pred), tp=len(tp), tp_group=len(grouped | tp),
                strict_wrong=s_wrong, strict_not_judged=s_nj, gt_pairs=len(gpairs), pairs_found=len(found), calls=met["vlm_calls"], frames=met["frames"])


def pool(rows):
    S = lambda k: sum(r[k] for r in rows)
    return dict(obj_recall=S("objs_found") / max(S("objs"), 1), ids_per_obj=S("tracks_found") / max(S("gt_found"), 1),
                purity=float(np.mean([r["purity_num"] for r in rows])), purity_strict=S("spur_maj") / max(S("spur_all"), 1),
                rel_P=S("tp") / max(S("pred"), 1), rel_P_strict=S("tp") / max(S("pred") + S("strict_wrong"), 1), rel_R=S("pairs_found") / max(S("gt_pairs"), 1),
                rel_P_group=S("tp_group") / max(S("pred"), 1), rel_P_group_strict=S("tp_group") / max(S("pred") + S("strict_wrong"), 1),
                unscorable=S("unscorable") / max(S("edges"), 1), not_judged_strict=S("strict_not_judged") / max(S("edges"), 1),
                struct=S("struct") / max(S("edges"), 1), edges_per_scene=S("edges") / len(rows), calls_per_frame=S("calls") / max(S("frames"), 1))


MET = ["obj_recall", "ids_per_obj", "purity", "purity_strict", "rel_P", "rel_P_strict", "rel_R", "unscorable", "not_judged_strict", "rel_P_group", "rel_P_group_strict"]
TITLE = dict(obj_recall="Objects found", ids_per_obj="IDs/object", purity="Purity (old)", purity_strict="Purity (strict)", rel_P="Rel. precision (old)",
             rel_P_strict="Rel. precision (strict)", rel_R="Rel. recall", unscorable="Unscorable (old)", not_judged_strict="Not judged (strict)",
             rel_P_group="Rel. precision (groups)", rel_P_group_strict="Rel. precision (groups, strict)")


def unit(scene): return "frl_apartment" if scene.startswith("frl_apartment") else scene    # Replica: the 6 frl_apartment scenes are one space


def boot(A, B, scenes, n=4000, seed=0):
    """Paired bootstrap over independent spaces (scenes of one space are resampled together)."""
    rng = np.random.default_rng(seed); out = defaultdict(list); units = sorted(set(map(unit, scenes)))
    idx = {u: [i for i, s in enumerate(scenes) if unit(s) == u] for u in units}
    for _ in range(n):
        ix = [i for u in rng.choice(units, len(units)) for i in idx[u]]; pa, pb = pool([A[i] for i in ix]), pool([B[i] for i in ix])
        for m in MET: out[m].append(pb[m] - pa[m])
    return {m: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for m, v in out.items()}


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or ["base", "combined"]
    opt = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--")); gtdir, out = opt.get("gt", "sg_gt2"), opt.get("out", "graph_eval")
    scenes = [s for s in EVAL if all((R / a / s / "metrics.json").exists() for a in names)]
    print(f"{len(scenes)}/{len(EVAL)} scenes finished by all of {names}")
    rows = {a: [scene_row(a, s, gtdir) for s in scenes] for a in names}; res = dict(scenes=scenes, pipelines={})
    L = [f"# Scene graph grade on {DATASET}: {len(scenes)} scenes", "", "| Pipeline | " + " | ".join(TITLE[m] for m in MET) + " | Edges/scene | VLM calls/frame |",
         "|---" * (len(MET) + 3) + "|"]
    for a in names:
        p = pool(rows[a]); ci = boot(rows[names[0]], rows[a], scenes) if a != names[0] else {}
        res["pipelines"][a] = dict(pool=p, ci_vs_first=ci, rows=rows[a])
        L.append(f"| {a} | " + " | ".join(f"{p[m]:.3f}" for m in MET) + f" | {p['edges_per_scene']:.1f} | {p['calls_per_frame']:.2f} |")
        if ci: L.append(f"| difference, 95% CI | " + " | ".join(f"{ci[m][0]:+.3f} to {ci[m][1]:+.3f}" for m in MET) + " | | |")
    json.dump(res, open(R / f"{out}.json", "w"), indent=1); (R / f"{out}.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
