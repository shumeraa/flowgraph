# flowgraph

**Scene graphs from plain RGB video, with no training.** Give it a video of a room. It returns the objects, one ID per object, and how they relate (`on`, `under`, `inside`, `next to`). It uses no depth, camera poses or 3D.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 700}}}%%
flowchart TD
  V["<b>RGB video</b>: 1 frame every 0.5 s"]
  D["<b>1. Detect</b>: Qwen3.8-27B (a VLM) names and boxes objects, SAM 3 turns boxes into masks"]
  T["<b>2. Track</b>: WAFT optical flow moves old masks into the new frame, overlap keeps the ID"]
  R["<b>3. Relate</b>: Qwen3.8-27B states relations between the tagged objects"]
  G["<b>Scene graph</b>: the objects in the room and how they relate"]
  V --> D --> T --> R --> G
```

### One frame, step by step

This is a real frame from a [Replica](https://github.com/facebookresearch/Replica-Dataset) apartment. Follow the pictures from **a** to **d**. Pictures a, b and d show the same frame, and c shows an earlier one.

![Steps a to d: boxes, masks, IDs in an earlier frame, IDs carried over](docs/figures/pipeline.jpg)

- **Step 1, Detect.** The VLM looks at the frame, then names and boxes each object (a). SAM 3 turns each box into an exact mask (b).
- **Step 2, Track.** Picture c is from 3 seconds earlier, when the camera was further back and the objects already had IDs. WAFT moves the masks from frame to frame, every half second, so the same object keeps the same ID and colour (d). The six large objects all keep theirs: bicycle 199, plant 204, pot 205, rug 206, television 209 and cabinet 210. Grey objects in c are out of view or no longer detected in d. The four books got their IDs between c and d. 248 is new: a dark blind that the VLM calls a door.
- **Step 3, Relate.** The VLM sees the frame with its IDs and states how the objects relate. The result for this frame, without walls and books:

```mermaid
flowchart LR
  P204([plant 204]) -- on --> P205([pot 205])
  P204 -- next to --- T209([television 209])
  P205 -- next to --- C210([cabinet 210])
  P205 -- on --> F173([floor 173])
  B199([bicycle 199]) -- on --> F173
  C210 -- on --> F173
  R206([rug 206]) -- on --> F173
```

## What we tested

The **baseline** is the pipeline described above, with nothing added: one VLM call to detect, SAM 3 for the masks, WAFT to track, and one VLM call to relate. An object that goes missing can get its ID back for up to 1.5 s.

We then tried eight **experimental methods**. Each one changes a single step and keeps the rest of the baseline:

| Step | Experimental method | What it adds |
|---|---|---|
| Detect | **Recheck** | asks the VLM about objects lost since the last frame |
| Detect | **Second call** | asks the VLM what it missed |
| Detect | **Zoom tiles** | asks the VLM again on 4 zoomed-in crops |
| Detect | **WAFT fill** | copies missed objects from the frames before and after |
| Track | **Longer gap** | WAFT can give an ID back for up to 4 s instead of 1.5 s |
| Track | **VLM re-ID** | the VLM compares a new object with earlier ones of the same type |
| Track | **DINOv2** | a new object takes the ID of the most similar-looking earlier object |
| Track | **DINOv2 + VLM** | DINOv2 picks 4 candidates and the VLM decides |

## What we found

- **Detection** is the solid part: the baseline finds 70% of the labelled objects in a frame, and 85% of its masks match something real. Every experimental detection method finds more objects but has lower mask precision.
- **Tracking** is reliable while an object stays in view or leaves for up to 1.5 s. After that, the baseline almost always gives it a new ID, so each object ends up with about 4 IDs. The experimental DINOv2 method fixes most of this but also merges different objects.
- **The final graph** is hard to grade automatically. Some experimental methods raise recall slightly, but none clearly raises precision, so the baseline is still our default.

## Evaluation

We grade the baseline and every experimental method on the same video. Each step gets its own grade, because a single score for the final graph hides which step failed. The test set is all 18 Replica scenes: 3,468 frames rendered along a walking path. Nothing was tuned on these scenes.

In every table, the baseline is the **bold** first row and the experimental methods are below it. ▲ means clearly better than the baseline and ▼ clearly worse (the 95% interval of the difference excludes zero). No mark means no clear difference.

### 1. Detection (VLM + SAM)

*Does it find the objects in a frame, and name them correctly?* 540 frames, 5,364 object views.

![Objects found by the baseline and by the experimental WAFT fill](docs/figures/detection.jpg)

*Green: found. Dashed red: missed. Purple: a mask that matches no object well enough to count. This frame was picked to show the effect, so the gain is larger than average.*

| Method | Found | Mask precision | Right name | VLM calls per frame |
|---|---|---|---|---|
| **Baseline** | **69.7%** | **84.7%** | **76.8%** | **1.0** |
| *Experimental:* | | | | |
| + Recheck | 75.1% ▲ | 79.7% ▼ | 75.2% ▼ | 1.9 |
| + Second call | 72.0% ▲ | 82.7% ▼ | 76.9% | 2.0 |
| + Zoom tiles | 74.8% ▲ | 80.2% ▼ | 76.9% | 5.0 |
| + WAFT fill | 77.3% ▲ | 75.2% ▼ | 75.2% ▼ | 1.0 |

- **Found**: share of labelled objects covered by a mask with IoU above 0.5. IoU is overlap divided by combined area.
- **Mask precision**: share of masks that match a labelled object, wall or floor.
- **Right name**: share of found objects given the correct class.

**Result:** WAFT fill finds the most objects at no extra VLM cost, but has the lowest mask precision.

**Caveats:** objects under 1,500 pixels (0.5% of the image) are not counted as misses. A correct mask can count as wrong if Replica splits the object differently, for example a countertop and its cabinet. Names are compared after mapping them to 40 broad classes, and catch-all classes are skipped.

### 2. Tracking (WAFT)

*Does an object keep its ID?* The baseline and the experimental tracking methods all get the same detections. The hard case is an object that leaves the view and comes back, which happens 3,802 times.

The baseline tracks with WAFT, which predicts where every pixel moves between two frames. We move each old mask along with it, and the new mask that overlaps it most takes over its ID:

![WAFT moves the masks of one frame onto the next](docs/figures/flow.jpg)

*Left: the IDs in one frame. Middle: the motion WAFT predicts; the arrows fan out because the camera walks forward. Right: the next frame, where the moved masks (filled) land on the new masks from SAM 3 (white outlines).*

When an object is gone for too long, there is no mask left to move:

![A television that comes back, and two different sofas](docs/figures/tracking.jpg)

*Top: the same television returns. The baseline splits it into two IDs, and DINOv2 reconnects it. Bottom: a different sofa appears. DINOv2 wrongly merges the two.*

| Method | IDs per object | Purity | Right ID on return | Another object's ID on return |
|---|---|---|---|---|
| **Baseline** | **3.92** | **96.5%** | **5.2%** | **2.6%** |
| *Experimental:* | | | | |
| + Longer gap | 3.59 ▲ | 94.0% ▼ | 16.0% ▲ | 4.9% ▼ |
| + VLM re-ID | 2.61 ▲ | 86.0% ▼ | 36.6% ▲ | 18.7% ▼ |
| + DINOv2 | 1.45 ▲ | 74.0% ▼ | 61.5% ▲ | 27.1% ▼ |
| + DINOv2 + VLM | 1.77 ▲ | 81.8% ▼ | 55.8% ▲ | 22.8% ▼ |

- **IDs per object**: how many IDs one real object gets. 1 is ideal.
- **Purity**: share of an ID's masks that lie on its main object. Low purity means different objects were merged.
- **Right ID on return**: the object gets its old ID back. Most other returns get a new ID, which splits the object but does not mix it up with another.

The baseline's 5.2% depends almost entirely on how long the object was away:

| Right ID on return | Away up to 1.5 s (230) | 2 to 4 s (533) | Over 4 s (3,039) |
|---|---|---|---|
| **Baseline** | **85.7%** | **0.2%** | **0.0%** |
| *Experimental:* | | | |
| + Longer gap | 83.5% | 76.9% | 0.2% |
| + DINOv2 | 76.1% | 69.8% | 58.9% |

**Result:** WAFT does its job over short gaps. Reconnecting objects after longer gaps needs appearance, and today that costs purity.

**Caveats:** another 922 returns could not be scored because the object was not detected before or after. The walking path revisits rooms, so long absences are common. Six of the 18 scenes are the same apartment rearranged, and the intervals in sections 1 and 2 treat them as independent, so they are somewhat too narrow. The exception is purity, where the six count as one.

### 3. Final scene graph

*Are the relations correct?* **Read these numbers as a rough comparison between methods, not as true accuracy.**

![Three graded relations](docs/figures/relations.jpg)

*Top: what the pipeline said. Bottom: the Replica objects it was graded against. The bag does sit on the kitchen unit, but Replica makes the countertop a separate object, so the statement counts as wrong.*

| Pipeline | Objects found | Relation precision | Relation recall | VLM calls per frame |
|---|---|---|---|---|
| **Baseline** | **81.7%** | **47.8%** | **23.2%** | **2.0** |
| *Experimental:* | | | | |
| + Recheck | 84.5% ▲ | 43.9% ▼ | 26.7% ▲ | 2.9 |
| + Second call | 83.6% ▲ | 48.4% | 24.0% | 3.0 |
| + Zoom tiles | 84.9% ▲ | 47.8% | 24.8% ▲ | 6.0 |
| + WAFT fill | 82.3% | 46.8% | 25.5% | 2.0 |
| + Longer gap | 81.8% | 43.6% ▼ | 23.0% | 2.0 |
| + VLM re-ID | 81.1% | 37.5% ▼ | 23.6% | 4.7 |
| + DINOv2 | 71.9% ▼ | 24.9% ▼ | 20.4% ▼ | 2.0 |
| + DINOv2 + VLM | 77.8% ▼ | 33.4% ▼ | 22.3% ▼ | 5.0 |

- **Objects found**: share of the scene's objects that appear in the graph at least once.
- **Relation precision**: share of the graph's scorable relations that are also in the ground truth.
- **Relation recall**: share of related object pairs, seen together in some frame, that the graph gets right.

**Result:** finding more objects raises recall by 1 to 3.5 points, clearly so only for Recheck and Zoom tiles. Zoom tiles does so at the same precision, but needs 3 times the VLM calls, and its precision falls from 32.8% to 29.1% if relations with unmatched objects count as wrong. Merging IDs lowers precision, because one wrong merge gives an object another object's relations.

**Why this score is unreliable:**
- **The ground truth is rules, not people.** Relations are computed from the 3D mesh. For example, `next to` means less than 0.5 m apart. A sensible statement can break a rule.
- **Many "wrong" relations are arguable.** Claude, an AI assistant, checked 10 that were marked wrong: it judged 4 to be real mistakes, 4 grading problems and 2 debatable. No person has confirmed this, and 10 is too few to correct the score.
- **About half of the relations (48%) cannot be scored,** mostly because an object in them has no match in the ground truth.
- **The rules changed once.** We fixed the rules for rugs and potted plants after seeing results. Baseline precision was 45.1% before and 47.8% after.

All 25 combinations of detection and tracking methods: [original rules](evals/graph_eval/results/replica.md), [revised rules](evals/graph_eval/results/replica_regrade.md). Full tables: [detection](evals/vlm_sam_eval/results_replica/results.md), [tracking](evals/permanence_eval/results_replica/results.md).

## Run it

Written for the Lonestar6 cluster. Setup, options and output format are in [docs/running.md](docs/running.md).

```bash
python3.10 -m venv .venv
.venv/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests               # CPU only, mock models
```

## Credits

All pictures and results use the Replica dataset. The frames are our own renders of its 3D scans, with our masks and labels drawn on top.

- **Replica**: Straub et al., [The Replica Dataset: A Digital Replica of Indoor Spaces](https://arxiv.org/abs/1906.05797), 2019.

Built on [Qwen](https://huggingface.co/Qwen), [SAM 3](https://huggingface.co/facebook/sam3), [WAFT](https://github.com/princeton-vl/WAFT) and [DINOv2](https://github.com/facebookresearch/dinov2).
