# Scene graph pipeline (final-project architecture)

`src/sg_pipeline.py` builds a scene graph from the RGB frames of one ScanNet scene and writes it as JSON. It starts from Aaron's
`src/sn_graph.py` (VLM boxes → SAM 3 masks → WAFT tracking → VLM relations) and adds the three modifications from the project
architecture document. `sn_graph.py` itself is unchanged.

## What happens per frame

| Step | What it does | VLM calls |
|---|---|---|
| 1. Detect | The VLM lists objects with a **name** ("office chair") and a **type** ("chair"). From frame 2 on, the prompt lists the types already used, so variants reuse a type instead of making a new one. SAM 3 turns each box into a mask. | 1 per frame |
| 2. Track | WAFT moves each recent object's last mask into this frame. Hungarian matching on mask IoU (≥ 0.3) keeps its ID. Objects missing up to 3 frames are still re-linked this way (one direct flow from the last frame they were seen). | 0 |
| **M1** Missing objects | Objects seen in the previous frame but not linked now. The VLM gets the previous frame (missing objects tagged) and this frame, and says for each whether it is still there and where. SAM 3 makes the mask; it joins the old ID. | ≤ 1 per frame |
| **M2** Same object again? | A detection that is still unlinked is compared with every earlier object **of the same type** (at most the 4 most recent): the VLM sees this frame with the new box, plus each candidate's last frame with its box, named candidate A–D. Answer = a letter (same object), "new" or "unsure" (a human decides); anything else, including a number, counts as new. | 1 per new object that has same-type candidates |
| 3. Relate | After tracking, each frame is drawn with ID tags and the VLM lists relations (on, under, next to, in front of, behind, inside). Each (subject, relation, object) is its own edge with the frames it holds in, so one pair can be "next to" in frames 0-14 and "behind" in 15-16. An edge is kept if stated in ≥ 2 frames (one-frame statements are treated as VLM noise). "A behind B" and "B in front of A" count as one edge. | 1 per frame |
| **M3** Persist | A kept relation is filled in over frames where one of its two objects was out of view, if it was stated just before and just after that gap. | 0 |

## Running it (on Lonestar6)

```bash
sbatch scripts/run_sg.sh scene0318_00                                            # full pipeline; prints a job id
sbatch --dependency=afterok:<job id> scripts/run_sg.sh scene0318_00 ablations    # no-m1, no-m2, no-m3, baseline
```

The ablations run after the full job so they share its VLM cache, but only the detection calls are reused (relation and M1/M2
prompts contain object IDs, which differ between variants). If the ablations job hits the 2 h limit, submit `no-m1`, `no-m2`,
`no-m3` and `baseline` as separate jobs, each chained to the previous with `--dependency=afterany:<job id>` so two jobs never
write the shared cache at once. A job stopped by the time limit still saves the VLM cache.

Or by hand, with a vLLM server already running at `VLM_URL` and started with `--limit-mm-per-prompt '{"image":6}'`:

```bash
cd src && python sg_pipeline.py scene0318_00 [--no-m1] [--no-m2] [--no-m3] [--noflow] [--sam1] [--frames N] [--human auto|ask|queue]
```

## Output: `out/sg/<scene>/<variant>/`

- `scene_graph.json` holds the graph:
  ```json
  {"scene": "scene0318_00", "frame_interval_s": 0.5, "frames": ["0", "15", "..."],
   "vertices": [{"id": 2, "label": "table_2", "type": "table", "name": "round table",
                 "last_frame": "frames/435.jpg", "crop": "crops/table_2_frame_435.png", "frames_seen": [0, 1, 4]}],
   "edges": [{"source": 1, "target": 2, "relation": "next to", "timesteps": [0, 1, 2, 3, 4], "observed": [0, 1, 4]}]}
  ```
  - `timesteps` are indices into `frames`. They include frames filled in by M3; `observed` has only the frames where the VLM stated the relation.
    `observed` is always a subset of `timesteps` (equal when nothing was filled, or with M3 off). They differ because the VLM can only
    describe objects it can see: a chair next to a table that is out of view in frames 3-7 gives `observed` = [0, 1, 2, 8, 9], and M3
    fills the gap so `timesteps` = [0 ... 9]. Keeping both separates real observations from M3's assumptions.
  - `last_frame` and `crop` are files next to the JSON. Each is the frame where the object was last seen, and the crop of the object from that frame.
- `graph.txt` is the same graph in readable form, with timesteps as ranges (`frames 0-14, 17-24`).
- `metrics.json` has the ID counts, VLM calls per kind, how often each step fired (`waft`, `m1_added`, `m2_same`, `m3_filled_frames`, …), and the identity metrics against ScanNet GT. The GT metrics use the same definitions as `sn_graph.py`, so they compare directly with the report's "10 vs 5 IDs" table.
- `review_queue.json` and `review/` list the cases where the VLM was unsure (see below).
- VLM answers are cached in `out/sg/<scene>/vlm_cache.json`, shared by all variants. A rerun only calls the server for prompts it hasn't seen yet.

## When the VLM is unsure (human in the loop)

A batch job can't ask anyone. With `--human queue` (what `run_sg.sh` uses), an unsure case is logged in `review_queue.json`, gets a
picture in `review/` (the new object next to each candidate), and is treated as a **new** object for now. That's the safe choice:
the report found splits are fixable later, while mixing up two objects is not.

To decide the cases yourself, rerun with `--human ask` in an interactive session (e.g. `idev`) with the vLLM server up. The script
shows each picture path and asks for a candidate letter, or Enter for a new object. Answers are saved in `human_answers.json` in the
variant folder and reused on later runs. Changing an answer can change the prompts after it, so the server must be running.

Or answer by hand: each `review_queue.json` entry lists candidates with a letter, their current object ID and a `ref`. Add the
question key `"<frame>:<det>"` mapped to the chosen candidate's `ref` (or `"new"`) to `human_answers.json` and rerun, e.g.
`{"8:2": "0:2"}`. A `ref` is where that object was first seen; object IDs are not used because they are renumbered when an earlier
answer changes. An answer that no longer names a candidate goes back into the queue (`human_stale` in `metrics.json`). Clear the
file after changing the detection prompt, the VLM, SAM, `MIN_AREA` or `DUP_IOU`, or deleting the VLM cache.

## Choices that differ from the architecture document

- **Tracking overlap uses masks, not boxes.** That is what the report measured (99.8% correct identity after 0.5 s). Boxes overlap
  much more easily between neighbouring objects.
- **WAFT still re-links short gaps (≤ 3 frames) before M2 runs.** It is free and accurate (84% re-identification after 1–2 s in the
  report), so the VLM is only asked about objects WAFT could not place.
- **M1 asks once per disappearance:** only for objects seen in the immediately previous frame. If the VLM says the object is gone,
  it isn't asked again; M2 takes over when the object comes back.
- **M2 compares with at most 4 earlier objects of the same type,** the most recently seen first, to keep each prompt at ≤ 5 images.
- **Relations can change over time.** `sn_graph.py` kept one relation per pair and only if it was stated in at least half the frames
  where both objects were visible. That drops relations that are true for part of the video, so here every relation stated in at
  least 2 frames is its own edge.
- **M3 does not fill a frame where both objects were visible** but the relation wasn't stated. There, the VLM saw both objects and
  did not report the relation, so it isn't assumed.
- **M3 only fills between two statements of the same relation.** It never extends an edge before its first statement or after
  its last one, so an object that leaves the view and never returns gets nothing filled.

## Tests

`tests/test_sg_pipeline.py` runs the whole builder on a synthetic 10-frame scene with a mock VLM, SAM and flow (CPU only, no
ScanNet). Its 18 tests check each modification and its ablation, the human review queue and answers, M2 answer parsing, the
JSON output and the parsing helpers:

```bash
pip install numpy scipy opencv-python-headless pillow pytest
python -m pytest tests/
```
