# Scene graph eval against ScanNet GT: 4 arms on the 30 walkthrough scenes

Graphs are the published walkthroughs (`$FLOWGRAPH_DATA/walkthroughs/<arm>/`), replayed from their VLM caches to save the masks
(`src/sg_replay.py`, `scripts/run_replay.sh`). All 120 replays reproduce the published `graph.txt` exactly, with 0 new VLM calls.
Scored by `src/sg_graph_eval.py`. Scenes: the 30 of 70 local scenes with the fewest annotated objects (5 to ~12), so easier than average.

Definitions (only annotated ScanNet objects count; extra objects are ignored):
- **Objects found**: GT objects visible (>= 1500 px) in >= 2 sampled frames that some kept track maps to (track = GT instance with IoU > 0.5 in most of its frames).
- **IDs per found object**: tracks per found GT object (1 is ideal). **Purity**: share of a track's matched frames on its main GT object (mean over scenes).
- **Relation precision**: edges whose two tracks map to two different GT objects, correct if GT v2 (`out/sg_gt2`, from the 3D mesh, frozen 2026-12-09) holds that relation. Edges that map to the same GT triple count once.
- **Relation recall**: GT v2 pairs found with a correct relation / GT v2 pairs whose objects are in view together in some sampled frame.
- **Unscorable edges**: an end is not an annotated object (unannotated object, poor mask) or is wall/floor (GT has no relations for them; share in brackets).

Values in percent except IDs/object. Brackets: 95% CI of the difference to Base (paired bootstrap over scenes).

## Eval split: 21 scenes

| Arm | Objects found | IDs per found object | Purity | Relation precision | Relation recall | Unscorable edges (wall/floor) | Edges/scene | VLM calls/frame |
|---|---|---|---|---|---|---|---|---|
| Base | 91.7 | 2.17 | 98.9 | 60.7 | 53.7 | 78% (44%) | 115 | 1.98 |
| + M1 + M2 (VLM recheck + VLM re-ID) | 92.4 [-1, +2] | 1.76 [-0.58, -0.25] | 92.8 [-9, -4] | 45.8 [-23, -8] | 59.9 [-2, +13] | 77% (40%) | 136 | 3.86 |
| + WAFT fill + DINOv2 | 85.8 [-9, -3] | 1.57 [-0.83, -0.39] | 85.6 [-18, -9] | 28.6 [-40, -25] | 47.5 [-12, -1] | 74% (40%) | 142 | 1.99 |
| + WAFT fill + DINOv2 + VLM | 88.5 [-5, -1] | 1.70 [-0.67, -0.29] | 88.2 [-14, -8] | 39.5 [-28, -16] | 52.8 [-9, +6] | 77% (41%) | 148 | 3.93 |

## All 30 scenes (21 eval + 9 dev): 30 scenes

| Arm | Objects found | IDs per found object | Purity | Relation precision | Relation recall | Unscorable edges (wall/floor) | Edges/scene | VLM calls/frame |
|---|---|---|---|---|---|---|---|---|
| Base | 90.3 | 2.29 | 99.1 | 61.1 | 51.8 | 79% (45%) | 112 | 1.98 |
| + M1 + M2 (VLM recheck + VLM re-ID) | 91.1 [-1, +2] | 1.77 [-0.72, -0.36] | 93.2 [-8, -4] | 46.1 [-21, -10] | 57.9 [-1, +12] | 78% (40%) | 133 | 3.84 |
| + WAFT fill + DINOv2 | 86.5 [-7, -1] | 1.64 [-0.84, -0.47] | 87.8 [-15, -8] | 30.3 [-37, -25] | 48.5 [-8, +1] | 74% (41%) | 139 | 2.00 |
| + WAFT fill + DINOv2 + VLM | 88.3 [-4, -0] | 1.76 [-0.72, -0.36] | 89.5 [-12, -7] | 39.7 [-27, -16] | 51.8 [-6, +5] | 78% (42%) | 144 | 3.93 |

## Notes
- Every variant cuts duplicate IDs (2.17 -> 1.57-1.76 on eval) but lowers purity and relation precision (0.61 -> 0.29-0.46), and none raises relation recall significantly. The best graph by precision is Base.
- The precision drop comes from identity, not from the relation step. Scored per frame, against the objects the two IDs actually cover in that frame, the VLM's statements are right equally often in all arms (eval: Base 72.2%, + M1 + M2 71.2%, + WAFT fill + DINOv2 70.8%, + DINOv2 + VLM 73.3%).
  In the graph, a merged ID gathers statements made about different physical objects, and all are credited to its main object. Of the variants' edges between objects the GT calls unrelated (WAFT fill + DINOv2: 407 vs Base 86; most >= 1 m apart), only 7-11% of the stating frames show both IDs on the objects they are scored as (Base: 55%).
- Purity misses part of this: it counts only frames on annotated objects, so an ID merged with an unannotated object can still look pure. (An earlier note here said the drop was "not only wrong merges", because edges between pure tracks drop too; that was this blind spot.)
- Material to check by eye: `python src/sg_precision_check.py` -> `out/replay/precision_check/` (edges.csv: every edge with verdict and GT for the pair; index.html: pictures for 3 scenes). Local only, it contains ScanNet frames.
- Objects found falls with DINOv2 (91.7 -> 85.8) because a wrongly merged track maps to only one of the objects it covers.
- About 78% of edges cannot be scored: ~40-45% have a wall/floor end, the rest touch objects ScanNet does not annotate (earlier check by eye: these are mostly real). Precision is therefore measured on ~22% of the graph.
- GT relations are rule-derived from the mesh, not human-labelled.
