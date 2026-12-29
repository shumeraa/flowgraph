# Earlier evaluation on ScanNet

The README before the switch to Replica. Its pictures are left out because ScanNet images may not be redistributed.

Turn an RGB video of a room into a scene graph: object nodes (a label and one ID per physical object) and relation edges
(`on`, `under`, `inside`, `next to`), each with the frames it holds in. No training, no depth and no 3D at run time.
Data: ScanNet v2. 20 dev scenes are used for tuning and 50 eval scenes only for final numbers. ScanNet depth and 3D annotations are used only to score the output.

## How it works

One frame every 0.5 s, processed in order:

1. **Detect**: Qwen3.8-27B (one call per frame) lists objects with names and boxes, and SAM 3 turns each box into a mask.
2. **Track**: WAFT optical flow moves the previous masks into the new frame. A Hungarian match on mask IoU keeps each object's ID. Objects that are missing for up to 3 frames are re-linked.
3. **Relate**: the frame is drawn with ID tags and the VLM lists relations between the tagged objects (one call per frame).
4. **Vote**: an edge is kept if it is stated in at least 2 frames.

Variants tested on top of this base:
- **M1**: the VLM rechecks objects lost since the last frame.
- **WAFT fill**: missed objects are copied in from the neighbouring frames with WAFT.
- **M2**: the VLM decides whether a new object is an old one.
- **DINOv2**: a new object takes the ID of the most similar earlier object.
- **DINOv2 + VLM**: DINOv2 picks 4 candidates and the VLM decides.

## Main results

All numbers are on the ScanNet **eval** split, with 95% bootstrap CIs over scenes. Only objects that ScanNet annotates count.

**Detection** (50 scenes, 1000 frames; [details](../evals/vlm_sam_eval/results/results.md)). The base finds 58.5% of annotated objects and names 81.5% of them correctly. WAFT fill finds the most: +8.0 points [7.0, 9.1] with no extra VLM calls. M1 gives +6.5 but needs 1.9 calls per frame.

**Re-identifying objects that come back** (50 scenes, 1660 returns; [details](../evals/permanence_eval/results/results.md)):

| Arm | Correct ID | Wrong object's ID |
|---|---|---|
| WAFT only (base) | 5.4% | 1.5% |
| DINOv2 | 44.2% | 32.1% |
| DINOv2 + VLM | 43.6% | 21.3% |

Reconnecting lost objects works, but it also merges different objects.

**Full scene graph** (21 eval scenes with the fewest objects, all 4 arms, scored against relations derived from the ScanNet 3D GT; [details](../evals/graph_eval/results/results.md)):

| Arm | Objects found | IDs per object | Purity | Relation precision | Relation recall | VLM calls/frame |
|---|---|---|---|---|---|---|
| **Base** | 91.7% | 2.17 | 98.9% | **60.7%** | 53.7% | 2.0 |
| + M1 + M2 | 92.4% | 1.76 | 92.8% | 45.8% | 59.9% | 3.9 |
| + WAFT fill + DINOv2 | 85.8% | **1.57** | 85.6% | 28.6% | 47.5% | 2.0 |
| + WAFT fill + DINOv2 + VLM | 88.5% | 1.70 | 88.2% | 39.5% | 52.8% | 3.9 |

Takeaways:
- Every variant cuts duplicate IDs, but each one also lowers purity and relation precision (all significant).
- No variant raises relation recall significantly.
- The improvements from the separate detection and tracking tests do **not** carry over to a better graph. By precision, the base pipeline gives the best graph.
- The cause is identity, not the relation step. Scored per frame on the objects actually tagged, the VLM is right about 72% of the time in every arm. A wrongly merged ID gathers relations about several objects into one node.
- Caveats:
  - About 78% of the edges can't be scored: around 40% touch a wall or floor, and the rest touch objects ScanNet doesn't annotate.
  - The GT relations come from rules on the 3D mesh, not from human labels.
  - These are the 30 smallest scenes.
