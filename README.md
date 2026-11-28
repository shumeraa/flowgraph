verview: Training-Free Scene Graph Generation from Video Using Scene Flow and Vision-Language Models
Goal
Build a system that takes an RGB-D video and outputs a scene graph: the objects in the scene and the relations between them. The system should need no annotated scene graph data. It does not need to run in real time. We start with static scenes and extend to dynamic scenes later.
Motivation
Scene graphs are a compact, structured representation of what is in a scene and how things relate (e.g. "cup on table", "person holding cup"). They support video question answering, robotics, and agent-based reasoning. Learning-based scene graph methods need large datasets with annotated objects and relations, and producing those annotations by hand is slow, expensive, and hard to scale to video and 3D. A pipeline that generates scene graphs automatically, with no manual labeling, can be used to create such datasets at scale, including for settings where no labeled data exists today.
Doing this with a vision-language model (VLM) is not straightforward. Running a VLM on every frame is expensive, and its outputs are often inconsistent from frame to frame, which makes the resulting labels noisy. We want a pipeline that processes only a subset of frames and still produces one consistent graph, reliable enough to serve as automatically generated dataset annotations.
Proposed Approach
Frame sampling. Select a subset of frames rather than processing every frame.
Object detection and segmentation. Detect objects on the sampled frames with an open-vocabulary detector and SAM/SAM2 masks.
Scene flow for correspondence. Estimate scene flow (3D motion) between frames with a pretrained foundation scene flow model. Use RGB-D input to lift pixels to 3D. The flow gives correspondences across frames, so the same physical object keeps one identity.
Flow-based regularization. Use the correspondences to catch wrong detections. A detection that is inconsistent with the flow across frames is down-weighted or removed.
Per-frame relation extraction. Query a VLM on each sampled frame for the relations between the objects in it.
Synchronization and aggregation. Map the per-frame VLM outputs onto the shared object identities. Resolve disagreements (voting, confidence weighting, or an LLM/VLM merge pass) and summarize everything into a single scene graph per scene.
Input: RGB-D video. Output: a scene graph per scene.
Related Work
FARM (Find Anything using Relational Spatial Memory, arXiv 2606.15476). A real-time robotics system that builds an online, object-centric, open-vocabulary 3D memory and answers relational language queries by parsing them into spatial predicates evaluated over that memory. It targets object retrieval on a static map, runs onboard a robot, and is not a full-scene or dynamic scene graph method. We differ in producing a whole-scene graph from video, using VLM-derived relations, and using scene flow for cross-frame consistency. 
SAMJAM (arXiv 2504.07867). Zero-shot video scene graph generation that combines Gemini frame-level scene graphs with SAM2 tracking. The closest prior pipeline to ours. We differ by using 3D scene flow and RGB-D input rather than 2D mask propagation, and by using flow to regularize detections.
Zero-Shot Monocular Scene Flow Estimation in the Wild (CVPR 2025). A candidate scene flow foundation model. Alternatives include optical flow models with depth priors such as FlowSeek.
Dynamic scene graph generation on video (e.g. Action Genome-based methods, off-the-shelf LMM studies). Mostly trained or evaluated on 2D video with annotations.
Datasets (to decide)
Action Genome is the standard dynamic scene graph benchmark but is 2D only.
For RGB-D static scenes, candidates are ScanNet and 3RScan/3DSSG (to verify).
A dataset with RGB-D video and dynamic content is still to be identified.
Open Questions
Which scene flow model to use, and how well it works on our data.
How to reconcile conflicting VLM relations across frames.
Whether the "agent" is a fixed pipeline or an LLM that chooses frames and tools.
How to evaluate without annotations, and what ground truth to compare against.
Frame sampling strategy: uniform, motion-based, or agent-chosen.

Todos
Dataset of streaming RGBD data with ground truth scene graph
What agent to use
Open-Source: How much space on TACC we have: determine which Qwen version to use
Closed-Source: Look into GPT, Claude
What Scene-Flow model to use
Model that can run on a100 gpu with best results
Segmentation model + how do we know where object is?
Do we want to ground based on the first frame in the video?
How to determine how camera pose (position and orientation) changes
Either have in dataset: Look into Star or remember to see if they have RGBD video data with pose of camera
If not, look into visual SLAM or other algorithms in order to determine how camera pose changes


Task Assignments:
Aaron: VLM Agent + Scene Flow model + Seg model 
Try to get running with a few accuracy tests

use /work/11808/shumera/ls6/projects/butterfly/butterfly/llm_judge/run_inference.sh and .py for reference on which partitionto use. you are on login node so no gpu


## Aaron's test run (VLM + scene flow + segmentation)
One model each, one scene: SceneNN `005` (HF `frankielp/scenenn`), 24 consecutive RGB-D frames at 2 fps, with camera poses and ground-truth mesh-projected instance masks (so identity across frames is checkable).
Setup: `.venv` (py3.10; `pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126`, then `-r requirements.txt`),
ZeroMSF cloned into `third_party/` (+ 7.3 GB checkpoint from its Google Drive link), data in `data/scenenn`.
Run: `sbatch scripts/run_seg_flow.sh`, then `sbatch scripts/run_vlm.sh` (needs `out/seg`), then `cd src && ../.venv/bin/python eval.py`. Jobs fit `gpu-a100-dev` (seg+flow ~4 min, VLM ~25 min, mostly 27B model load).

| Part | Model | Result |
|---|---|---|
| Seg | Grounding DINO base + SAM ViT-base, fixed 18-word vocab, score cut 0.3 | Vs GT instances (area >= 1500 px): finds 33% of 236 GT objects (IoU>0.5); 93% of its 106 masks match a GT object. Chosen from a sweep (`scripts/run_seg_sweep.sh`, `src/sweep.py`): fixed vocab beat a 50-word vocab and a Qwen-proposed per-frame vocab at every cut (best F1 0.50 at cut 0.2, 0.48 at 0.3). Tiny DINO was worse (75% precision at 31% recall). Recall is capped partly because GT includes many unlabeled fragments. |
| Scene flow | ZeroMSF, scale-aligned to depth | EPE 0.070 m vs 0.193 m for zero flow (23 consecutive pairs; GT from pose+depth, valid on 51-80% of pixels). |
| Identity via flow | warp GT instance masks with flow | Same-instance IoU in the next frame: 0.55 with predicted flow (84% kept at IoU>0.3), vs 0.75 with GT-pose flow and 0.32 with no motion. Flow clearly helps and is below the pose upper bound. |
| VLM | Qwen3.8-27B (vLLM, TP=2; already cached; /work has ~700 GB free) | Relations are plausible when checked by eye (lamp on desk, trashcan next to door, ...). With the final detections, the same object pair keeps the same predicate across consecutive frames in 21/23 cases (91%; was 80% with tiny DINO), and the bad labels ("printer", "trashcan box") are gone. |

Takeaways: the detector is the weak link (recall and labels), not the VLM or flow. Next: better detection vocabulary/labels (or VLM-proposed object list), and use flow to filter detections.
Earlier smoke run on a ScanNet sample (stride-20 frames, no GT) gave the same picture but could not test identity; superseded by this run.
