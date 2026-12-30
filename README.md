# flowgraph

flowgraph builds a scene graph from an ordinary RGB video of a room. The graph lists the objects, gives each one an ID, and records how they relate (`on`, `under`, `inside`, `next to`). It uses pretrained models only, so there is nothing to train, and it doesn't need depth, camera poses or a 3D scan.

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

## Example

The pictures below come from one of the [Replica](https://github.com/facebookresearch/Replica-Dataset) apartments. (a), (b) and (d) are the same frame. (c) is from 3 seconds earlier.

![VLM boxes, SAM 3 masks, and object IDs in two frames](docs/figures/walkthrough.jpg)

First the VLM names the objects it sees and draws a box around each (a), and SAM 3 turns the boxes into masks (b). WAFT then follows the masks from frame to frame, two frames per second, so an object that had an ID in (c) still has it in (d). We only drew the six objects that were tracked in both frames. The books and the "door", which is really a dark blind, were picked up after (c).

Last, the VLM gets the frame with the IDs drawn on it and is asked how the objects relate. Leaving out walls and books, it answered:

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

## Baseline and experiments

We call the pipeline above the **baseline**. It makes one VLM call per frame to detect objects and one to relate them, and if an object disappears, WAFT can pick it up again for up to 1.5 s.

We also tried eight changes to it, four for detection and four for tracking. Each was tested on its own, with everything else left as in the baseline.

| | Experiment | Change |
|---|---|---|
| Detection | Recheck | Ask the VLM about objects that were there in the last frame but are now missing |
| | Second call | Ask the VLM what it missed |
| | Zoom tiles | Run the VLM again on 4 zoomed-in crops |
| | WAFT fill | Copy missed objects over from the previous and next frames |
| Tracking | Longer gap | Let WAFT pick an object up again for up to 4 s |
| | VLM re-ID | Ask the VLM whether a new object is an earlier one of the same type |
| | DINOv2 | Reuse the ID of the earlier object that looks most similar |
| | DINOv2 + VLM | DINOv2 picks 4 candidates and the VLM chooses |

## Results

We ran everything on all 18 Replica scenes (3,468 frames, rendered along a walking path) and didn't tune anything on them. Detection, tracking and the final graph are scored separately, since one score for the graph wouldn't tell us which part went wrong.

In short, detection works well. Tracking works until an object has been out of view for more than 1.5 s, and after that it nearly always comes back with a new ID. DINOv2 fixes many of those cases but also mixes up different objects. None of the experiments clearly improved the precision of the final graph, so we still use the baseline.

In the tables, the arrow next to each metric shows which direction is better: ↑ means higher is better, ↓ means lower is better. 🟢 marks a result that is better than the baseline and 🟥 one that is worse. We only mark a difference if its 95% confidence interval excludes zero. VLM calls and the breakdown by time away have no markers because we didn't run that test on them.

### Detection

![Ground truth, baseline and WAFT fill on one frame](docs/figures/detection.jpg)

Green objects were found and dashed red ones were missed. Purple masks don't match any object well enough to count. We picked this frame because WAFT fill helps a lot here; the average gain is smaller.

| | Found ↑ | Mask precision ↑ | Right name ↑ | VLM calls per frame ↓ |
|---|---|---|---|---|
| **Baseline** | **69.7%** | **84.7%** | **76.8%** | **1.0** |
| *Experimental* | | | | |
| + Recheck | 75.1% 🟢 | 79.7% 🟥 | 75.2% 🟥 | 1.9 |
| + Second call | 72.0% 🟢 | 82.7% 🟥 | 76.9% | 2.0 |
| + Zoom tiles | 74.8% 🟢 | 80.2% 🟥 | 76.9% | 5.0 |
| + WAFT fill | 77.3% 🟢 | 75.2% 🟥 | 75.2% 🟥 | 1.0 |

- **Found**: labelled objects covered by a mask with IoU (overlap divided by combined area) above 0.5.
- **Mask precision**: masks that match a labelled object, a wall or the floor.
- **Right name**: found objects that got the correct class.

These numbers come from 540 frames with 5,364 object views. WAFT fill finds the most objects and needs no extra VLM calls, but it also adds the most bad masks.

Objects smaller than 1,500 pixels (0.5% of the image) don't count as missed. Some good masks count as wrong because Replica splits objects differently, for example a countertop and the cabinet under it. Names are compared using 40 broad classes, and we skip the catch-all ones.

### Tracking

WAFT predicts how every pixel moves between two frames. We shift the old masks by that motion, and the new mask that overlaps a shifted one the most gets its ID.

![Masks in one frame, WAFT motion, masks in the next frame](docs/figures/motion.jpg)

The camera turns left here, so everything moves to the right. In the last picture, the shifted masks are filled in and the new SAM 3 masks are outlined in white. Part of the sofa (32) isn't filled in because it was outside the first frame. We used frames one second apart to make the motion easier to see; normally they are half a second apart.

This stops working when an object is gone for too long:

![A TV that comes back into view, and two different sofas](docs/figures/tracking.jpg)

In the top row the same TV comes back after 30 s. The baseline gives it a new ID, while DINOv2 recognises it. In the bottom row DINOv2 gets it wrong and gives a second sofa the ID of the first. Green titles mean the ID is right, red ones that it is wrong.

| | IDs per object ↓ | Purity ↑ | Right ID on return ↑ | Another object's ID on return ↓ |
|---|---|---|---|---|
| **Baseline** | **3.92** | **96.5%** | **5.2%** | **2.6%** |
| *Experimental* | | | | |
| + Longer gap | 3.59 🟢 | 94.0% 🟥 | 16.0% 🟢 | 4.9% 🟥 |
| + VLM re-ID | 2.61 🟢 | 86.0% 🟥 | 36.6% 🟢 | 18.7% 🟥 |
| + DINOv2 | 1.45 🟢 | 74.0% 🟥 | 61.5% 🟢 | 27.1% 🟥 |
| + DINOv2 + VLM | 1.77 🟢 | 81.8% 🟥 | 55.8% 🟢 | 22.8% 🟥 |

- **IDs per object**: how many IDs one real object ends up with. Ideally 1.
- **Purity**: how much of an ID's masks belong to one object. It drops when different objects get merged.
- **Right ID on return**: how often an object that left the view gets its old ID back. Most of the others get a new ID.

Objects left the view and came back 3,802 times. How long they were gone makes all the difference to whether they get their old ID back:

| Right ID on return ↑ | up to 1.5 s (n=230) | 2 to 4 s (n=533) | over 4 s (n=3,039) |
|---|---|---|---|
| **Baseline** | **85.7%** | **0.2%** | **0.0%** |
| *Experimental* | | | |
| + Longer gap | 83.5% | 76.9% | 0.2% |
| + DINOv2 | 76.1% | 69.8% | 58.9% |

So WAFT is enough for short gaps. For longer ones we need to compare what objects look like, and so far that merges too many of them.

We couldn't score another 922 returns because the object wasn't detected before or after. Long absences are common here because the camera path revisits rooms. Six of the scenes are the same apartment with the furniture moved around. Except for purity, the detection and tracking intervals treat them as independent, which makes them a bit too narrow.

### Scene graph

Replica doesn't come with relations, so we worked them out from the position and shape of each labeled object in the 3D scan. Roughly, an object is `on` another if that object is directly beneath it and holds it up, `under` if the other object is above it, `inside` if most of it lies within the other object, and `next to` if the two are less than 0.5 m apart and none of the others apply.

This makes grading the final graph tricky. The correct answers come from these rules, not from people, so a sensible relation can still be marked wrong. About half of the baseline's relations (48%) can't be graded at all, usually because one of the objects has no match in Replica. The scores are still useful for comparing methods, since every method is graded by the same rules, but they don't tell you how accurate the graph really is.

![Three relations from the pipeline, with Replica's answer above each](docs/figures/relation_examples.jpg)

Above each picture is the relation the pipeline gave and what Replica says for the same two objects. In the middle one, the bag really is on the kitchen cabinet. It counts as wrong because Replica labels the countertop (yellow) as its own object, so for Replica the bag is on the countertop and not on the cabinet.

| | Objects found ↑ | Relation precision ↑ | Relation recall ↑ | VLM calls per frame ↓ |
|---|---|---|---|---|
| **Baseline** | **81.7%** | **47.8%** | **23.2%** | **2.0** |
| *Experimental* | | | | |
| + Recheck | 84.5% 🟢 | 43.9% 🟥 | 26.7% 🟢 | 2.9 |
| + Second call | 83.6% 🟢 | 48.4% | 24.0% | 3.0 |
| + Zoom tiles | 84.9% 🟢 | 47.8% | 24.8% 🟢 | 6.0 |
| + WAFT fill | 82.3% | 46.8% | 25.5% | 2.0 |
| + Longer gap | 81.8% | 43.6% 🟥 | 23.0% | 2.0 |
| + VLM re-ID | 81.1% | 37.5% 🟥 | 23.6% | 4.7 |
| + DINOv2 | 71.9% 🟥 | 24.9% 🟥 | 20.4% 🟥 | 2.0 |
| + DINOv2 + VLM | 77.8% 🟥 | 33.4% 🟥 | 22.3% 🟥 | 5.0 |

- **Objects found**: objects in the scene that show up in the graph at least once.
- **Relation precision**: relations in the graph that are also in the ground truth, out of those we can score.
- **Relation recall**: related pairs seen together in some frame that the graph gets right.

Finding more objects raises recall by 1 to 3.5 points, though only Recheck and Zoom tiles do so clearly. Zoom tiles keeps the same precision but makes 3 times as many VLM calls. If relations with unmatched objects count as wrong, its precision is 29.1%, against 32.8% for the baseline. Merging IDs hurts precision, because an object that gets the wrong ID also gets another object's relations.

We changed the rules for rugs and potted plants after seeing the first results, which moved the baseline's precision from 45.1% to 47.8%.

We also ran all 25 combinations of detection and tracking methods, scored with the [original](evals/graph_eval/results/replica.md) and [revised](evals/graph_eval/results/replica_regrade.md) rules. The full [detection](evals/vlm_sam_eval/results_replica/results.md) and [tracking](evals/permanence_eval/results_replica/results.md) tables are in the repo too.

## Setup

The code is written for the Lonestar6 cluster.

```bash
python3.10 -m venv .venv
.venv/bin/pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests               # CPU only, mock models
```

To rerun the evaluation above on Replica:

```bash
sbatch scripts/run_replica_render.sh           # render the frames and ground truth
sbatch scripts/run_replica.sh                  # run every method and score it
```

[docs/running.md](docs/running.md) explains how to get the data and models, how to run a single scene or method, and what the output looks like.

## References

All frames shown here are our own renders of the Replica scans, with our masks and labels drawn on top.

- Straub et al., [The Replica Dataset: A Digital Replica of Indoor Spaces](https://arxiv.org/abs/1906.05797), 2019.

Built on [Qwen](https://huggingface.co/Qwen), [SAM 3](https://huggingface.co/facebook/sam3), [WAFT](https://github.com/princeton-vl/WAFT) and [DINOv2](https://github.com/facebookresearch/dinov2).
