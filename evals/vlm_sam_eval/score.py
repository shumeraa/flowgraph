"""Score the arms of run.py against ScanNet 2D GT. Only annotated objects count: labelled, >= MIN_AREA px in the frame, not wall / floor /
ceiling. Predictions that match no such object are ignored (no precision). A GT object is found if some mask has IoU > 0.5; the mask with
the best IoU gives its label. Label metrics use NYU40 classes and skip GT objects of a catch-all class (otherstructure/-furniture/-prop).
Strict precision (new, for ScanNet++): every mask of an arm counts. A mask is right if IoU > 0.5 with any GT instance (any size, walls
too), not judged if >= half of its pixels are ignore pixels (sn_common.gt_ignore: no annotation, no surface, anonymized), else an extra.
F1 (strict) = 2 * found * precision / (found + precision): the rule for picking the best detection change on ScanNet++.
Writes results/objects.csv (one row per GT object x frame x arm), frames.csv, results.json, results.md, examples/*.jpg.
95% CIs: bootstrap over scenes, the same resampled scenes for every arm (paired).   Usage: python score.py [--partial] [--select]"""
import csv, json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, cv2
from run import ARMS, DEV, EVAL, H, HERE, MIN_AREA, OUT, SPP, W, done
from sn_common import DATASET, NYU40, REPLICA, STRUCT, gt, gt_ignore, rgb, word_to_nyu

cv2.setNumThreads(1)
SPLIT = "select" if "--select" in sys.argv else "test"                 # ScanNet++: --select scores the selection scenes (picks the winner)
SCENES = DEV if SPLIT == "select" else EVAL
RES = HERE / ("results_replica" if REPLICA else f"results_spp_{SPLIT}" if SPP else "results"); CATCH_ALL = {38, 39, 40}; NBOOT = 10000
TITLE = dict(base="Base", m1="Base + M1", pass2="Base + second call", tiles="Zoom tiles", fill="WAFT fill")
METRICS = dict(found_label="Found + correct label", found="Found", label_acc="Label accuracy", mean_iou="Mask IoU of found")
SIZES = [("small (<5k px)", 0, 5000), ("medium (5-20k)", 5000, 20000), ("large (>20k)", 20000, 10**9)]


def load(s):
    meta = json.load(open(OUT / s / "pred.json")); z = np.load(OUT / s / "pred.npz")
    def get(a, i):
        nm = meta["names"][a][str(i)]
        return (np.unpackbits(z[f"{a}_{i}"], axis=1)[:, :H * W].astype(bool), nm) if nm else (np.zeros((0, H * W), bool), [])
    return meta, get


def score_scene(s):
    meta, get = load(s); rows, frows = [], []
    for i, f in zip(meta["scored"], meta["frame_ids"]):
        ins, info = gt(s, f); flat = ins.reshape(-1); ign = gt_ignore(s, f).reshape(-1); allg = [g for g in info]
        objs = [(g, c, a) for g, (c, a) in info.items() if a >= MIN_AREA and c > 0 and c not in STRUCT]
        bm, bn = get("base", i)
        for a in ARMS:
            ms, nm = (bm, bn) if a == "base" else (lambda x: (np.concatenate([bm, x[0]]), bn + x[1]))(get(a, i))
            calls, sec = meta["cost"]["base"][str(i)]
            if a != "base": c2, s2 = meta["cost"][a][str(i)]; calls += c2; sec += s2
            area = ms.sum(1); right = ignored = 0
            for k in range(len(ms)):                                  # strict precision: every mask, against every GT instance
                cnt = np.bincount(flat[ms[k]], minlength=1); best = max((cnt[g] / (area[k] + info[g][1] - cnt[g]) for g in allg if g < len(cnt)), default=0)
                if best > 0.5: right += 1
                elif ign[ms[k]].mean() >= 0.5: ignored += 1
            frows.append(dict(scene=s, frame=f, arm=a, gt_objects=len(objs), calls=calls, seconds=round(sec, 3), masks=len(ms), masks_right=right, masks_not_judged=ignored))
            for g, c, ar in objs:
                inter = ms[:, flat == g].sum(1); v = inter / (area + ar - inter) if len(ms) else np.zeros(0)
                k = int(v.argmax()) if len(v) else -1; best = float(v[k]) if k >= 0 else 0.0; ok = best > 0.5
                rows.append(dict(scene=s, frame=f, gt_id=g, gt_class=NYU40[c - 1], area=ar, arm=a, best_iou=round(best, 4), found=int(ok),
                                 label_counts=int(c not in CATCH_ALL), pred_label=nm[k] if ok else "", label_correct=int(ok and word_to_nyu(nm[k]) == c),
                                 mask_from=("" if not ok else "base" if k < len(bn) else a)))
    return rows, frows


def suff(rows, scenes):
    """per arm: (scenes, 6) sums: objects, found, label-countable objects, countable found, countable correct, sum IoU of found"""
    S = {a: np.zeros((len(scenes), 6)) for a in ARMS}; ix = {s: k for k, s in enumerate(scenes)}
    for r in rows:
        f, lc = r["found"], r["label_counts"]
        S[r["arm"]][ix[r["scene"]]] += (1, f, lc, f * lc, r["label_correct"] * lc, r["best_iou"] * f)
    return S


def metrics(x):
    """x (..., 6) -> dict of arrays"""
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(found_label=x[..., 4] / x[..., 2], found=x[..., 1] / x[..., 0], label_acc=x[..., 4] / x[..., 3], mean_iou=x[..., 5] / x[..., 1])


def ci(v): return [float(q) for q in np.nanpercentile(v, [2.5, 97.5])]


def analyse(rows, scenes):
    wts = np.random.default_rng(0).multinomial(len(scenes), np.ones(len(scenes)) / len(scenes), NBOOT).astype(float)
    S = suff(rows, scenes); P = {a: metrics(S[a].sum(0)) for a in ARMS}; B = {a: metrics(wts @ S[a]) for a in ARMS}
    R = {a: {m: dict(value=float(P[a][m]), ci=ci(B[a][m])) for m in METRICS} for a in ARMS}
    D = {f"{a} - {b}": {m: dict(value=float(P[a][m] - P[b][m]), ci=ci(B[a][m] - B[b][m])) for m in METRICS}
         for k, b in enumerate(ARMS) for a in ARMS[k + 1:]}
    return R, D, {a: S[a].sum(0).tolist() for a in ARMS}


def strict(rows, fr, scenes):
    """precision with extras counted, share of masks not judged, F1 (strict) per arm, and the difference from base; paired bootstrap"""
    ix = {s: k for k, s in enumerate(scenes)}; X = {a: np.zeros((len(scenes), 5)) for a in ARMS}    # objects, found, masks, judged, right
    for r in rows: X[r["arm"]][ix[r["scene"]], :2] += (1, r["found"])
    for r in fr: X[r["arm"]][ix[r["scene"]], 2:] += (r["masks"], r["masks"] - r["masks_not_judged"], r["masks_right"])
    def m(x):
        with np.errstate(invalid="ignore", divide="ignore"):
            rec, pre = x[..., 1] / x[..., 0], x[..., 4] / x[..., 3]
            return dict(precision=pre, not_judged=1 - x[..., 3] / x[..., 2], f1=2 * rec * pre / (rec + pre), masks_per_frame=x[..., 2])
    wts = np.random.default_rng(0).multinomial(len(scenes), np.ones(len(scenes)) / len(scenes), NBOOT).astype(float)
    P = {a: m(X[a].sum(0)) for a in ARMS}; B = {a: m(wts @ X[a]) for a in ARMS}; ks = ("precision", "not_judged", "f1")
    V = {a: {k: dict(value=float(P[a][k]), ci=ci(B[a][k])) for k in ks} for a in ARMS}
    G = {a: {k: dict(value=float(P[a][k] - P["base"][k]), ci=ci(B[a][k] - B["base"][k])) for k in ks} for a in ARMS[1:]}
    return V, G


def examples(scenes, rows, n=40):
    """One frame per scene: RGB and, per arm, the GT outlines. green = found + right label, yellow = found, other label, red = missed"""
    d = RES / "examples"; d.mkdir(parents=True, exist_ok=True); by = {}
    for r in rows: by.setdefault((r["scene"], r["frame"]), []).append(r)
    rng = np.random.default_rng(1)
    for s in scenes[:n]:
        fs = sorted({f for (q, f), v in by.items() if q == s and len(v) >= 3 * len(ARMS)}) or sorted(f for q, f in by if q == s)
        if not fs: continue
        f = fs[rng.integers(len(fs))]; img = np.array(rgb(s, f)); ins, _ = gt(s, f); pan = [img.copy()]
        cv2.putText(pan[0], f"{s} frame {f}", (8, 26), 0, 0.8, (255, 255, 255), 4); cv2.putText(pan[0], f"{s} frame {f}", (8, 26), 0, 0.8, (0, 0, 0), 2)
        for a in ARMS:
            p = (img * 0.6).astype(np.uint8)
            for r in by[s, f]:
                if r["arm"] != a: continue
                c = (255, 60, 60) if not r["found"] else (60, 230, 60) if r["label_correct"] else (255, 220, 0)
                m = (ins == r["gt_id"]).astype(np.uint8); cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(p, cs, -1, c, 2)
                ys, xs = np.nonzero(m); t = r["gt_class"] + (f" / {r['pred_label']}" if r["found"] else "")
                x = int(np.clip(xs.mean() - 5 * len(t), 2, max(2, W - 10 * len(t))))
                cv2.putText(p, t, (x, int(ys.mean())), 0, 0.5, (0, 0, 0), 3); cv2.putText(p, t, (x, int(ys.mean())), 0, 0.5, c, 1)
            cv2.putText(p, TITLE[a], (8, 26), 0, 0.8, (255, 255, 255), 2); pan.append(p)
        im = np.concatenate([np.concatenate(pan[:3], 1), np.concatenate(pan[3:], 1)])
        cv2.imwrite(str(d / f"{s}_{f}.jpg"), im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    scenes = [s for s in SCENES if done(s)]
    if len(scenes) < len(SCENES) and "--partial" not in sys.argv: sys.exit(f"only {len(scenes)}/{len(SCENES)} scenes done (use --partial)")
    with ProcessPoolExecutor(8) as ex: out = list(ex.map(score_scene, scenes))
    rows = [r for a, _ in out for r in a]; fr = [r for _, b in out for r in b]; RES.mkdir(exist_ok=True)
    for name, rs in (("objects", rows), ("frames", fr)):
        with open(RES / f"{name}.csv", "w", newline="") as f: w = csv.DictWriter(f, rs[0].keys()); w.writeheader(); w.writerows(rs)
    R, D, N = analyse(rows, scenes); SV, SG = strict(rows, fr, scenes)
    best = max(ARMS, key=lambda a: SV[a]["f1"]["value"])
    cost = {a: {k: float(np.mean([r[k] for r in fr if r["arm"] == a])) for k in ("calls", "seconds")} for a in ARMS}
    sub = {"size": {n: [r for r in rows if lo <= r["area"] < hi] for n, lo, hi in SIZES},
           "class": {c: [r for r in rows if r["gt_class"] == c] for c in sorted({r["gt_class"] for r in rows})}}
    S2 = {g: {n: dict(zip(("values", "gains", "sums"), analyse(v, scenes))) for n, v in d.items() if v} for g, d in sub.items()}
    json.dump(dict(scenes=len(scenes), frames=len(fr) // len(ARMS), values=R, gains=D, sums=N, cost=cost, by=S2, strict=SV, strict_gains=SG, best_by_strict_f1=best), open(RES / "results.json", "w"), indent=1)
    pc = lambda d: f"{100 * d['value']:.1f} [{100 * d['ci'][0]:.1f}, {100 * d['ci'][1]:.1f}]"; pg = lambda d: f"{100 * d['value']:+.1f} [{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}]"
    n = N["base"]; L = [f"# VLM + SAM eval: {len(scenes)} scenes, {len(fr) // len(ARMS)} frames, {n[0]:.0f} GT object views ({n[2]:.0f} with a countable label)", "",
         f"Percent, with 95% CI (bootstrap over scenes). Only annotated {'Replica' if REPLICA else 'ScanNet'} objects count; extra predictions are ignored.", "",
         "| Arm | " + " | ".join(METRICS.values()) + " | VLM calls/frame | s/frame* |", "|---" * (len(METRICS) + 3) + "|"]
    L += [f"| {TITLE[a]} | " + " | ".join(pc(R[a][m]) for m in METRICS) + f" | {cost[a]['calls']:.2f} | {cost[a]['seconds']:.1f} |" for a in ARMS]
    L += ["", "*Summed call latency and compute, measured with the GPUs shared by several workers: too high in absolute terms, rough comparison only.", "",
          "## Gain over base (points)", "", "| Arm | " + " | ".join(METRICS.values()) + " |", "|---" * (len(METRICS) + 1) + "|"]
    L += [f"| {TITLE[a]} | " + " | ".join(pg(D[f'{a} - base'][m]) for m in METRICS) + " |" for a in ARMS[1:]]
    L += ["", "## Arm vs arm (points)", "", "| Pair | " + " | ".join(METRICS.values()) + " |", "|---" * (len(METRICS) + 1) + "|"]
    L += [f"| {k} | " + " | ".join(pg(v[m]) for m in METRICS) + " |" for k, v in D.items() if not k.endswith("- base")]
    for g, m in (("size", "found"), ("class", "found")):
        L += ["", f"## Found, by {g}", "", "| " + g + " | object views | Base | " + " | ".join(TITLE[a] + " gain" for a in ARMS[1:]) + " |", "|---" * (len(ARMS) + 2) + "|"]
        L += [f"| {k} | {v['sums']['base'][0]:.0f} | {pc(v['values']['base'][m])} | " + " | ".join(pg(v["gains"][f"{a} - base"][m]) for a in ARMS[1:]) + " |"
              for k, v in (S2[g].items() if g == "size" else sorted(S2[g].items(), key=lambda t: -t[1]["sums"]["base"][0]))]
    L += ["", "## Every mask counted (strict precision)", "",
          "A mask is right if it matches any GT instance (IoU > 0.5), not judged if at least half of it lies on pixels without GT. "
          f"F1 uses Found and this precision. Best F1: **{TITLE[best]}**.", "",
          "| Arm | Precision | Masks not judged | F1 (strict) | F1 gain over base |", "|---|---|---|---|---|"]
    L += [f"| {TITLE[a]} | {pc(SV[a]['precision'])} | {pc(SV[a]['not_judged'])} | {pc(SV[a]['f1'])} | " + (pg(SG[a]["f1"]) if a != "base" else "-") + " |" for a in ARMS]
    (RES / "results.md").write_text("\n".join(L) + "\n"); print("\n".join(L)); examples(scenes, rows)


if __name__ == "__main__": main()
