"""Stage 3 (used on Replica, FLOWGRAPH_DATASET=replica): build full scene graphs with a chosen detection change and a chosen tracking change, keeping every raw output.
  python graph_run.py work <name> --det D --track T     (GPU + vLLM server; loops over sn_common.EVAL, resumable, several workers OK)
  python graph_run.py status <name>
  D: base | m1 | pass2 | tiles | fill          (the arms of evals/vlm_sam_eval)
  T: waft | gap8 | m2 | dino | dino_vlm        (the arms of evals/permanence_eval; dino uses the threshold that eval picked)
The two pipelines of the final grade: name "base" = --det base --track waft, and the stage 1 winner + stage 2 winner.
Relations: prompt v1, kept if stated in >= MIN_STATED frames (as in the walkthroughs). A track is kept if seen in >= MIN_SEEN frames, not
counting masks added by WAFT fill (as in sg_walk_fd).
Output $FLOWGRAPH_DATA/<dataset>/out/graphs/<name>/<scene>/: scene_graph.json, graph.txt, frames/, crops/ (sg_pipeline.write_outputs), dump.json + masks.npz
(every mask with its track and source, every relation statement per frame before the vote), metrics.json (written last = done).
VLM answers: one cache per scene (out/graphs/vlm/<scene>.jsonl), pre-filled with the detector answers of the stage 1 and 2 evals."""
import argparse, json, os, sys, time, traceback
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "evals/vlm_sam_eval"), str(HERE.parent / "evals/permanence_eval")]
import sg_pipeline as SG
import run as vs                                                          # VLM client, SAM loader, extra detection calls, scene locks
import perm                                                               # DINOv2 crops / embedding, Arm.link_similar / reidentify
from sn_common import EVAL, OUT, frames_of, rgb

DETS, TRACKS = ("base", "m1", "pass2", "tiles", "fill"), ("waft", "gap8", "m2", "dino", "dino_vlm")
ROOT = OUT / "graphs"


def dino_threshold():
    p = perm.HERE / "results_spp_select/results.json"
    return json.load(open(p))["threshold"] if p.exists() else 0.60          # picked on ScanNet++ selection scenes if present; else 0.60 = the ScanNet dev pick (Replica)


class G(SG.Builder):
    """Builder with every detection done up front (fill needs the next frame, DINOv2 needs all crops), then the pipeline's own steps."""
    link_similar, sims = perm.Arm.link_similar, perm.Arm.sims

    def setup(self, det, track, emb_fn, thr):
        self.det_kind, self.track_kind, self.emb_fn, self.thr = det, track, emb_fn, thr
        self.mode = track if track in ("m2", "dino_vlm") else None        # perm.Arm.reidentify reads self.mode
        self.m1, self.m2, self.m3 = det == "m1", track in ("m2", "dino_vlm"), False

    def detect(self, i): pass

    def prepare(self):
        for i in range(self.n):
            SG.Builder.detect(self, i)
            if self.det_kind in ("pass2", "tiles"):
                img = self.imgs[i]; base = self.dets[i]
                if self.det_kind == "pass2":
                    base_text = self.vlm.vlm.ask("detect", [img], SG.P_DET.format(), 3000)["text"]   # the answer Builder.detect just used (cached, not counted again)
                    objs = vs.parse(self.vlm("pass2", [vs.draw_found(img, base_text)], vs.P_PASS2, 3000))
                else:
                    objs = [x for o in vs.ORIGINS for x in vs.untile(vs.parse(self.vlm("tile", [vs.tile(img, o)], vs.P_TILE, 3000)), o)]
                for d in vs.add_masks(img, objs, base, self.sam):
                    self.dets[i].append(dict(name=d["name"], type=d["name"], mask=d["mask"], src=self.det_kind)); self.assign[i].append(None)
            if i % 40 == 0: self.log(f"detected {i}/{self.n}")
        if self.det_kind == "fill":
            base = [[dict(name=(d["name"], d["type"]), mask=d["mask"]) for d in f] for f in self.dets]
            for i in range(self.n):
                near = {k: base[k] if 0 <= k < self.n else [] for k in (i - 1, i, i + 1)}
                for d in vs.fill(i, near, self.flow):
                    self.dets[i].append(dict(name=d["name"][0], type=d["name"][1], mask=d["mask"], src="fill")); self.assign[i].append(None)
                    self.stats["filled"] += 1
        if self.track_kind in ("dino", "dino_vlm"):
            flat = [(i, b) for i in range(self.n) for b in range(len(self.dets[i]))]; self.emb = [[None] * len(f) for f in self.dets]
            for (i, b), e in zip(flat, self.emb_fn([perm.obj_crop(self.imgs[i], self.mask(i, b)) for i, b in flat]) if flat else []): self.emb[i][b] = e

    def track(self, i):
        SG.Builder.track(self, i)                                         # MAXGAP is set per run (gap8 -> 8)
        if self.track_kind == "dino": self.link_similar(i)

    def link(self, t, i, b, how):
        if self.track_kind in ("dino", "dino_vlm") and b >= len(self.emb[i]):          # a mask M1 added after prepare(): embed it too
            self.emb[i].append(self.emb_fn([perm.obj_crop(self.imgs[i], self.mask(i, b))])[0])
        SG.Builder.link(self, t, i, b, how)

    def reidentify(self, i, b):
        return perm.Arm.reidentify(self, i, b) if self.track_kind == "dino_vlm" else SG.Builder.reidentify(self, i, b)

    def run(self):
        self.prepare(); return SG.Builder.run(self)

    def relations(self):
        self.stats["ids_created"] = len(self.tracks)
        for t in [t for t, tr in self.tracks.items() if sum(self.dets[i][b]["src"] != "fill" for i, b in tr["seen"]) < SG.MIN_SEEN]: del self.tracks[t]
        return SG.Builder.relations(self)


def run_scene(s, name, det, track, sam, flow_of, emb_fn, url):
    D = ROOT / name / s; D.mkdir(parents=True, exist_ok=True); t0 = time.time()
    fr = frames_of(s); imgs = [rgb(s, f) for f in fr]
    vlm = vs.VLM(url, ROOT / "vlm" / f"{s}.jsonl")
    for src in (perm.DET_CACHE / s / "vlm.jsonl", perm.OUT / s / "vlm.jsonl"):   # detector / extra-call / re-ID answers of stages 1 and 2
        if src.exists():
            for l in open(src):
                try: r = json.loads(l); vlm.cache.setdefault(r["key"], r)
                except (json.JSONDecodeError, KeyError): pass
    ask = vs.Asker(vlm); SG.MAXGAP = 8 if track == "gap8" else 3
    B = G(imgs, ask, sam, flow_of(imgs), human="queue", rel_prompts=["v1"], log=lambda m: print(f"{time.strftime('%T')} {name} {s} {m}", flush=True))
    B.setup(det, track, emb_fn, dino_threshold())
    try: keep, edges, _ = B.run()
    finally: vlm.f.close()
    _, txt = SG.write_outputs(B, keep, edges, fr, D, s); (D / "graph.txt").write_text(txt)
    met = dict(scene=s, name=name, det=det, track=track, dino_threshold=B.thr if track == "dino" else None, frames=len(fr),
               ids_created=B.stats["ids_created"], ids_kept=len(keep), edges=len(edges), vlm_calls=ask.calls, truncated_answers=ask.cut,
               events=dict(B.stats), seconds=round(time.time() - t0))
    met.update(SG.gt_metrics(B, keep, s, fr)); SG.write_dump(B, keep, s, fr, D)
    tmp = D / "metrics.json.tmp"; json.dump(met, open(tmp, "w"), indent=1); os.replace(tmp, D / "metrics.json")
    print(f"DONE {name} {s} {len(fr)} frames {met['seconds']}s ids {len(keep)} edges {len(edges)} calls {ask.calls}", flush=True)


def done(name, s): return (ROOT / name / s / "metrics.json").exists()


def work(name, det, track):
    import torch
    from waft_flow import load_waft, flow
    sam = vs.patient(vs.load_sam()); wm = load_waft("cuda"); fl = vs.patient(flow)
    emb_fn = perm.load_dino() if track in ("dino", "dino_vlm") else None
    url = os.environ.get("VLM_URL", "http://localhost:8000/v1/chat/completions"); fails = 0
    def flow_of(imgs):
        cache = {}
        def f(a, b):
            if (a, b) not in cache: cache[a, b] = fl(wm, np.array(imgs[a]), np.array(imgs[b])).cpu().numpy()
            torch.cuda.empty_cache(); return cache[a, b]
        return f
    for rnd in range(2):
        for s in sorted(EVAL, key=lambda s: -len(frames_of(s))):
            if done(name, s): continue
            old = vs.OUT; vs.OUT = ROOT / name; rel = vs.claim(s); vs.OUT = old             # lock files live next to this run's outputs
            if not rel: continue
            try:
                if not done(name, s): run_scene(s, name, det, track, sam, flow_of, emb_fn, url)
            except Exception: fails += 1; print("FAILED", name, s, flush=True); traceback.print_exc()
            finally: rel(); torch.cuda.empty_cache()
    print("worker finished,", fails, "failures", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["work", "status"]); ap.add_argument("name")
    ap.add_argument("--det", choices=DETS, default="base"); ap.add_argument("--track", choices=TRACKS, default="waft"); a = ap.parse_args()
    if a.cmd == "work": work(a.name, a.det, a.track)
    else: k = sum(done(a.name, s) for s in EVAL); print(f"{a.name}: {k}/{len(EVAL)} scenes done"); sys.exit(k < len(EVAL))
