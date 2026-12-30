# Running flowgraph (details)

Scene graph from RGB video only (no depth or 3D at run time). For one ScanNet scene the pipeline outputs object nodes (label + identity)
and relation edges (`on`, `under`, `inside`, `next to`), each with the frames it holds in.

## Pipeline

Frames are sampled every 0.5 s (every 15th ScanNet frame). For each frame in order:

1. **Detect**: a VLM (Qwen3.8-27B, served by vLLM) lists objects with a name, type and box; SAM 3 turns each box into a mask.
2. **Track**: WAFT optical flow warps each earlier object's mask into the new frame; Hungarian matching on mask IoU keeps identities
   (objects missing up to 3 frames are re-linked with one direct flow from their last-seen frame).
3. **Relate**: each frame is drawn with ID tags and the VLM lists relations between tagged objects (prompt `v1`). An edge is kept if it is
   stated in at least 2 frames.
4. **Score** (optional): GT relations are derived from the ScanNet 3D annotations (`sg_gtrel.py`); the pipeline never sees them.

Optional modifications M1/M2/M3 (missing-object recovery, VLM re-identification, relation persistence) are in `src/sg_pipeline.py` but
off by default: on the dev scenes they gave no gain. See `docs/sg_pipeline.md` for them and the output format.

## Layout

```
src/sg_pipeline.py        the pipeline (detect, track, relate, outputs)
src/sn_common.py          ScanNet paths, GT 2D masks, label map      src/sn_flowlib.py   mask warping
src/waft_flow.py          WAFT wrapper                               src/sg_gtrel.py     GT relations from 3D
src/sg_relscore.py        relation precision / recall vs that GT     src/sg_round3.py    pooled scoring over dev/eval
scripts/extract_frames.py .sens -> rgb/instance/label frames         scripts/run_scene.sh  one scene end to end (Slurm)
splits/{dev,eval}.txt     20 dev scenes (tuning), 50 eval scenes (final numbers only)
tests/                    CPU tests with a mock VLM, SAM and flow
```

## Setup (Lonestar6)

Data and models are in `/work/11808/shumera/ls6/flowgraph_shared_resources` (`scannet/`, `models/waft/`, `hf_cache/`, `containers/`).
Set `FLOWGRAPH_DATA=<dir>` to use another copy.

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
git clone https://github.com/princeton-vl/WAFT third_party/WAFT   # code only; the checkpoint is $FLOWGRAPH_DATA/models/waft/waft_a1_recommended.pth
python -m pytest tests                                            # CPU check, 18 tests, ~30 s
```

You also need access to the gated `facebook/sam3` repo (already cached in `hf_cache`) and the vLLM container `containers/vllm-0.18.0.sif`.

## Run one scene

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

## Many scenes

Run `scripts/run_scene.sh` per scene, then pool: `python src/sg_round3.py rel:v1` (dev) or `python src/sg_round3.py --split eval rel:v1`.
Use eval for final numbers only. Extract a whole split with `python scripts/extract_frames.py splits/dev.txt`.
