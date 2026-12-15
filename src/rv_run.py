"""Human review dataset, step 1 (GPU + vLLM server): run the pipeline on one scene and find where M1, M2 and M3 apply.
  base : the unmodified pipeline (VLM boxes -> SAM 3 -> WAFT -> relations, prompt v1). At each place where M1 or M2 would apply, the
         modification is asked and its answer recorded, but the baseline is not changed.
  m2   : base + M2 + M3. Only used for M3 cases that need an object to keep its ID after a long absence.
Usage: python rv_run.py <scene> [--frames N]     Output: out/review/runs/<scene>/{base,m2}.pkl, cases.pkl (read by rv_build.py)"""
import argparse, os, pickle, re, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import sg_pipeline as SG
from sg_pipeline import Builder, VLM, json_list, json_obj, box_px, truthy, tag_image, red_box, iou, LETTERS, P_DET, P_MISS, P_REID
from sn_common import OUT, frames_of, rgb

pack = lambda m: np.packbits(m)


class Probe(Builder):
    """The baseline. Queues the M1 / M2 questions at every place they apply; probe() asks them afterwards, so they cannot affect it."""
    def __init__(self, *a, **k):
        super().__init__(*a, m1=False, m2=False, **k); self.q1, self.q2 = [], []

    def step(self, i):
        self.detect(i); self.track(i)
        miss = [t for t, tr in self.tracks.items() if tr["last_i"] == i - 1] if i else []          # same rule as Builder.recover_missing
        if miss:
            self.q1.append(dict(i=i, miss=[(t, self.ttype(t), self.tracks[t]["last_b"]) for t in miss], assign=list(self.assign[i]),
                                img=tag_image(self.imgs[i - 1], [(t, self.last_mask(t)) for t in miss])))
        for b, d in enumerate(self.dets[i]):
            if self.assign[i][b] is not None: continue
            here = {a for a in self.assign[i] if a is not None}                                     # same rule as Builder.reidentify
            c = sorted((t for t in self.tracks if t not in here and self.ttype(t) == d["type"]), key=lambda t: -self.tracks[t]["last_i"])[:SG.MAX_CAND]
            if c: self.q2.append(dict(i=i, b=b, type=d["type"], cands=[(t, self.tracks[t]["last_i"], self.tracks[t]["last_b"]) for t in c]))
            self.new_track(i, b)

    def probe(self):
        def ask1(q):
            tags = ", ".join(f"{t}={ty}" for t, ty, _ in q["miss"])
            return self.vlm("m1_missing", [q["img"], self.imgs[q["i"]]], P_MISS.format(tags=tags), 800)
        def ask2(q):
            ims = [red_box(self.imgs[q["i"]], self.mask(q["i"], q["b"]))] + [red_box(self.imgs[i], self.mask(i, b)) for _, i, b in q["cands"]]
            desc = ", ".join(f"image {k + 2} = candidate {LETTERS[k]}" for k in range(len(q["cands"])))
            return str(json_obj(self.vlm("m2_reid", ims, P_REID.format(type=q["type"], cands=desc), 200)).get("answer")).strip()
        with ThreadPoolExecutor(8) as ex: a1, a2 = list(ex.map(ask1, self.q1)), list(ex.map(ask2, self.q2))
        m1, m2 = [], []
        for q, ans in zip(self.q1, a1):
            i, got = q["i"], {}
            for o in json_list(ans):
                try: t = int(o.get("id"))
                except (AttributeError, TypeError, ValueError): continue
                bx = box_px(o.get("bbox_2d"))
                if truthy(o.get("visible")) and bx is not None and t not in got: got[t] = bx
            for t, ty, b in q["miss"]:
                r = dict(i=i, track=t, type=ty, prev=(i - 1, b), result="not found", mask=None)
                if t in got:
                    m = np.asarray(self.sam(self.imgs[i], got[t][None])[0], bool); ov = [iou(m, d["mask"]) for d in self.dets[i]]
                    k = int(np.argmax(ov)) if ov else -1
                    if m.sum() < SG.MIN_AREA: r["result"] = "too small"
                    elif k >= 0 and ov[k] >= SG.M1_IOU and q["assign"][k] is not None: r["result"] = "conflict"      # spot belongs to another object
                    elif k >= 0 and ov[k] >= SG.M1_IOU: r.update(result="found", mask=pack(self.dets[i][k]["mask"]))
                    else: r.update(result="found", mask=pack(m))
                m1.append(r)
        for q, ans in zip(self.q2, a2):
            g = re.fullmatch(r"(?:candidate\s+)?([A-D])[.)]?", ans, re.I); k = LETTERS.index(g.group(1).upper()) if g else None
            m2.append(dict(q, answer=k if k is not None and k < len(q["cands"]) else "unsure" if "unsure" in ans.lower() else "new"))
        return dict(m1=m1, m2=m2)


def dump(B, out):
    keep, edges, _ = out
    return dict(dets=[[dict(name=d["name"], type=d["type"], src=d["src"], mask=pack(d["mask"])) for d in D] for D in B.dets], assign=B.assign,
                keep=sorted(keep), types={t: B.ttype(t) for t in B.tracks}, edges=edges, stats=dict(B.stats), calls=dict(B.vlm.calls))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--frames", type=int, default=0); a = ap.parse_args()
    D = OUT / "review/runs" / a.scene; D.mkdir(parents=True, exist_ok=True); t0 = time.time()
    if (D / "m2.pkl").exists(): print("skip", a.scene); return
    fr = frames_of(a.scene); fr = fr[:a.frames] if a.frames else fr; imgs = [rgb(a.scene, f) for f in fr]
    url = os.environ.get("VLM_URL", "http://localhost:8000/v1/chat/completions"); mk = lambda: VLM(url, D / "vlm_cache.json")
    vlm = mk()
    with ThreadPoolExecutor(8) as ex: list(ex.map(lambda im: vlm("detect", [im], P_DET.format(), 3000), imgs))      # fill the cache in parallel
    vlm.save(); sam, flow = SG.make_sam(), SG.make_flow(imgs)
    def save(x, name): pickle.dump(x, open(D / f"{name}.tmp", "wb")); os.replace(D / f"{name}.tmp", D / f"{name}.pkl")
    B = Probe(imgs, mk(), sam, flow, log=lambda *_: None, rel_prompts=["v1"])
    save(dict(dump(B, B.run()), frames=fr), "base"); print(a.scene, f"base {time.time() - t0:.0f}s", dict(B.stats), flush=True)
    c = B.probe(); B.vlm.save(); save(c, "cases"); print(a.scene, f"cases {time.time() - t0:.0f}s", {k: len(v) for k, v in c.items()}, flush=True)
    B = Builder(imgs, mk(), sam, flow, m1=False, human="queue", log=lambda *_: None, rel_prompts=["v1"])
    save(dict(dump(B, B.run()), frames=fr), "m2"); B.vlm.save(); print(a.scene, f"m2 {time.time() - t0:.0f}s", dict(B.stats), flush=True)


if __name__ == "__main__":
    main()
