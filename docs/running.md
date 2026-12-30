# Running flowgraph (details)

Scene graph from RGB video only (no depth or 3D at run time). For each scene the pipeline outputs object nodes (label + identity)
and relation edges (`on`, `under`, `inside`, `next to`), each with the frames it holds in.

## Pipeline

Frames are sampled every 0.5 s (every 15th ScanNet frame; the Replica renders already have this spacing). For each frame in order:

1. **Detect**: a VLM (Qwen3.8-27B, served by vLLM) lists objects with a name, type and box; SAM 3 turns each box into a mask.
2. **Track**: WAFT optical flow warps each earlier object's mask into the new frame; Hungarian matching on mask IoU keeps identities
   (objects missing up to 3 frames are re-linked with one direct flow from their last-seen frame).
3. **Relate**: each frame is drawn with ID tags and the VLM lists relations between tagged objects (prompt `v1`). An edge is kept if it is
   stated in at least 2 frames.
4. **Score** (optional): GT relations are derived from the 3D annotations of Replica or ScanNet (`sg_gtrel.py`); the pipeline never sees them.

Optional modifications M1/M2/M3 (missing-object recovery, VLM re-identification, relation persistence) are in `src/sg_pipeline.py` but
off by default: on the dev scenes they gave no gain. See `docs/sg_pipeline.md` for them and the output format.

## Layout

```
src/sg_pipeline.py        the pipeline (detect, track, relate, outputs)
src/sn_common.py          dataset paths, GT 2D masks, label map      src/sn_flowlib.py   mask warping
src/waft_flow.py          WAFT wrapper                               src/sg_gtrel.py     GT relations from 3D
src/sg_relscore.py        relation precision / recall vs that GT     src/sg_round3.py    pooled scoring over dev/eval
src/replica_data.py       Replica: render RGB and GT per frame       src/replica_paths.py camera paths
src/replica_ptex.py       Replica: RGB from the original textures    src/graph_run.py    any detection + tracking combination
src/graph_eval.py         scores those graphs                        evals/              detection and tracking evals, all results
scripts/run_replica*.sh   the Replica evaluation (Slurm)             splits/replica.txt  the 18 Replica scenes
scripts/extract_frames.py .sens -> rgb/instance/label frames         scripts/run_scene.sh  one scene end to end (Slurm)
splits/{dev,eval}.txt     20 dev scenes (tuning), 50 eval scenes (final numbers only)
tests/                    CPU tests with a mock VLM, SAM and flow
```

## Setup (Lonestar6)

Data and models are in `/work/11808/shumera/ls6/flowgraph_shared_resources` (`replica/`, `scannet/`, `models/waft/`, `hf_cache/`, `containers/`).
Set `FLOWGRAPH_DATA=<dir>` to use another copy.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
git clone https://github.com/princeton-vl/WAFT third_party/WAFT   # code only; the checkpoint is $FLOWGRAPH_DATA/models/waft/waft_a1_recommended.pth
python -m pytest tests                                            # CPU check, 18 tests, ~30 s
```

You also need access to the gated `facebook/sam3` repo (already cached in `hf_cache`) and the vLLM container `containers/vllm-0.18.0.sif`.

## Replica evaluation

This produces the numbers in the README. It uses all 18 Replica v1 scenes, and nothing is tuned on them. `FLOWGRAPH_DATASET=replica` switches the
shared code to Replica (the scripts below set it). Everything is written to `$FLOWGRAPH_DATA/replica/`, except the score tables in `evals/`.

You need three things besides the setup above:

- **The dataset.** Put the 17 release files `replica_v1_0.tar.gz.parta?` from [Replica-Dataset](https://github.com/facebookresearch/Replica-Dataset/releases/tag/v1.0)
  and [additional_habitat_configs.zip](http://dl.fbaipublicfiles.com/habitat/Replica/additional_habitat_configs.zip) in
  `$FLOWGRAPH_DATA/replica/raw/tar/` (32 GB, 43 GB more once unpacked). The render script unpacks them.
- **A second environment for rendering**, with Python 3.9, habitat-sim 0.3.3 (headless) and open3d 0.18. The render scripts expect it at
  `/work/11808/shumera/ls6/envs/habitat`; change that path in them if yours is elsewhere.
- **ScanNet's label map**, `scannetv2-labels.combined.tsv`, in `$FLOWGRAPH_DATA/scannet/raw/`. It maps object names to the 40 classes used for scoring.

```bash
mkdir -p out
sbatch scripts/run_replica_render.sh      # camera paths, RGB frames, GT masks, GT relations
sbatch scripts/run_replica.sh             # detection, tracking, then the scene graphs, each with its scores
```

Both can be resubmitted if they run out of time, since finished scenes are skipped. By default the second one runs all 25 detection x tracking
combinations, which takes days. To run only some of it:

```bash
# one scene, baseline only (about an hour)
sbatch -p gpu-a100-dev -t 2:00:00 --export=ALL,FLOWGRAPH_SCENES=room_0,PIPES=base+waft scripts/run_replica.sh
# scene graphs for two combinations, skipping the detection and tracking evals
sbatch --export=ALL,STAGES=3,PIPES="base+waft fill+waft" scripts/run_replica.sh
```

| In the README | Detection option | In the README | Tracking option |
|---|---|---|---|
| Baseline | `base` | Baseline | `waft` |
| Recheck | `m1` | Longer gap | `gap8` |
| Second call | `pass2` | VLM re-ID | `m2` |
| Zoom tiles | `tiles` | DINOv2 | `dino` |
| WAFT fill | `fill` | DINOv2 + VLM | `dino_vlm` |

A combination is named `<detection>+<tracking>`, so the baseline is `base+waft`.

The scores land in `evals/vlm_sam_eval/results_replica/`, `evals/permanence_eval/results_replica/` and, for the graphs,
`$FLOWGRAPH_DATA/replica/out/graphs/graph_eval.{md,json}`. The last one uses the original relation rules. The README uses the revised ones (rugs and
potted plants), which you get with:

```bash
export FLOWGRAPH_DATASET=replica
for s in $(cat splits/replica.txt); do .venv/bin/python src/sg_gtrel.py $s --v3; done
.venv/bin/python src/graph_eval.py base+waft fill+waft --gt=sg_gt3 --out=graph_eval_v3    # the first one is the reference for the intervals
```

The scoring steps need no GPU, but run them on a compute node.

## Run one ScanNet scene

Scene names are in `splits/dev.txt` and `splits/eval.txt`. Extracted frames live in `scannet/extracted/<scene>/{rgb,instance,label}/`;
a scene without them is extracted from its `.sens` automatically.

```bash
mkdir -p out
sbatch scripts/run_scene.sh scene0318_00          # log: out/scene.<job id>.out
```

The job uses the 3 GPUs of a `gpu-a100-dev` node (vLLM on GPUs 0,1; SAM 3 + WAFT on GPU 2) and runs, in `src/`:

```bash
python sg_pipeline.py scene0318_00 --human queue --variant rel --no-m1 --no-m2 --no-m3 --rel-prompts v1 --dump
python sg_gtrel.py scene0318_00        # GT relations -> out/sg_gt2/scene0318_00.json
python sg_relscore.py rel              # relation precision / recall for every scene in out/sg
```

Variations: `FLAGS="--rel-prompts v0,v1 --dump" sbatch scripts/run_scene.sh <scene> <variant>`; drop `--no-m*` to enable M1/M2/M3.
A cold model load can take 1.5 to 70 min. Only one job per user runs at a time.

By hand on a node (`idev -A CCR25016 -p gpu-a100-dev`): start the server as in `scripts/run_scene.sh`, then run the three commands above with
`CUDA_VISIBLE_DEVICES=2`. The server URL is `VLM_URL` (default `http://localhost:8000/v1/chat/completions`).

## Output: `out/sg/<scene>/<variant>/`

- `scene_graph.json` (vertices; edges with `timesteps` / `observed`) and `graph.txt` (readable)
- `metrics.json` (ID counts, VLM calls, identity vs GT), `dump.json` + `masks.npz` (per-frame detections and raw relation statements)
- `frames/`, `crops/` (last frame and crop of each object); `../vlm_cache.json` caches VLM answers, so reruns are fast

`sg_relscore.py` reports precision, recall and F1 for on / under / inside / next to (front/behind are no longer used: they depend on the camera and could not be scored).

## Many ScanNet scenes

Run `scripts/run_scene.sh` per scene, then pool: `python src/sg_round3.py rel:v1` (dev) or `python src/sg_round3.py --split eval rel:v1`.
Use eval for final numbers only. Extract a whole split with `python scripts/extract_frames.py splits/dev.txt`.
