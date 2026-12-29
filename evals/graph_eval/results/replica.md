# Replica scene-graph grade: 25 pipelines, 18 scenes

3468 frames. Pipelines are <detection>+<tracking>; baseline = base+waft.

## Findings

- No pipeline clearly beats the baseline (base+waft) on relation precision. Baseline: precision 45.1% (old rule), 30.9% (strict), recall 22.3%.
- Better re-identification costs precision. The dino arms cut IDs per object from 3.98 to about 1.5, but merge different objects: strict purity falls to 69-74% and precision roughly halves.
- Extra detection raises recall a little. Highest: m1+waft, 25.8% against 22.3%, with about 1.5x the VLM calls and lower strict precision (26.3% against 30.9%).

Suggestion to check later, not a result: fill+waft raises recall to 24.6% at about the same VLM calls; old-rule precision holds, strict precision drops from 30.9% to 28.8%. Otherwise keep the baseline.

Marks: (+) higher / (-) lower than baseline, 95% interval excludes zero.

## Relation precision, old rule (%)

| detection \ tracking | waft | gap8 | m2 | dino | dino_vlm |
|---|---|---|---|---|---|
| base | 45.1 | 41.1 (-) | 35.1 (-) | 23.3 (-) | 31.4 (-) |
| m1 | 41.7 (-) | 38.1 (-) | 32.7 (-) | 23.1 (-) | 30.5 (-) |
| pass2 | 45.8 | 40.8 (-) | 34.5 (-) | 23.0 (-) | 32.3 (-) |
| tiles | 45.4 | 39.6 (-) | 34.1 (-) | 21.4 (-) | 31.7 (-) |
| fill | 44.5 | 40.9 (-) | 33.5 (-) | 20.7 (-) | 31.8 (-) |

## Relation precision, strict rule (%)

| detection \ tracking | waft | gap8 | m2 | dino | dino_vlm |
|---|---|---|---|---|---|
| base | 30.9 | 30.2 (-) | 26.3 (-) | 20.6 (-) | 25.5 (-) |
| m1 | 26.3 (-) | 25.1 (-) | 22.8 (-) | 20.0 (-) | 23.5 (-) |
| pass2 | 30.3 (-) | 28.5 (-) | 25.6 (-) | 19.9 (-) | 25.6 (-) |
| tiles | 27.6 (-) | 25.1 (-) | 23.6 (-) | 18.2 (-) | 23.6 (-) |
| fill | 28.8 (-) | 27.0 (-) | 23.1 (-) | 17.3 (-) | 23.4 (-) |

## Relation recall (%)

| detection \ tracking | waft | gap8 | m2 | dino | dino_vlm |
|---|---|---|---|---|---|
| base | 22.3 | 22.2 | 22.5 | 19.6 (-) | 21.5 (-) |
| m1 | 25.8 (+) | 25.1 (+) | 25.1 | 21.5 | 23.9 |
| pass2 | 23.2 | 22.8 (+) | 23.3 (+) | 20.7 (-) | 22.8 |
| tiles | 24.0 (+) | 23.2 (+) | 24.3 (+) | 20.4 (-) | 23.4 |
| fill | 24.6 (+) | 24.3 | 24.3 | 21.7 | 25.3 |

## IDs per real object (1 is ideal)

| detection \ tracking | waft | gap8 | m2 | dino | dino_vlm |
|---|---|---|---|---|---|
| base | 3.98 | 3.65 (-) | 2.66 (-) | 1.46 (-) | 1.81 (-) |
| m1 | 4.03 | 3.67 (-) | 2.70 (-) | 1.45 (-) | 1.90 (-) |
| pass2 | 4.09 (+) | 3.77 (-) | 2.85 (-) | 1.55 (-) | 1.94 (-) |
| tiles | 4.28 (+) | 3.94 | 3.02 (-) | 1.61 (-) | 2.01 (-) |
| fill | 3.99 | 3.70 (-) | 2.90 (-) | 1.62 (-) | 2.02 (-) |

## Track purity, strict (%)

| detection \ tracking | waft | gap8 | m2 | dino | dino_vlm |
|---|---|---|---|---|---|
| base | 96.5 | 94.0 (-) | 86.0 (-) | 74.0 (-) | 81.8 (-) |
| m1 | 92.7 (-) | 90.8 (-) | 83.3 (-) | 71.3 (-) | 79.2 (-) |
| pass2 | 96.4 | 93.8 (-) | 85.7 (-) | 73.7 (-) | 82.3 (-) |
| tiles | 96.7 | 94.1 (-) | 86.4 (-) | 73.6 (-) | 82.7 (-) |
| fill | 96.0 (-) | 93.4 (-) | 85.4 (-) | 69.2 (-) | 81.4 (-) |

## Track purity, old (%)

| detection \ tracking | waft | gap8 | m2 | dino | dino_vlm |
|---|---|---|---|---|---|
| base | 97.9 | 96.5 (-) | 86.8 (-) | 81.8 (-) | 83.2 (-) |
| m1 | 96.2 (-) | 94.9 (-) | 86.1 (-) | 80.9 (-) | 82.0 (-) |
| pass2 | 98.2 | 96.3 (-) | 87.4 (-) | 81.8 (-) | 84.7 (-) |
| tiles | 98.1 | 96.5 (-) | 87.5 (-) | 82.2 (-) | 83.6 (-) |
| fill | 98.2 (+) | 96.6 (-) | 88.6 (-) | 80.9 (-) | 84.8 (-) |

## Objects found (%)

| detection \ tracking | waft | gap8 | m2 | dino | dino_vlm |
|---|---|---|---|---|---|
| base | 81.7 | 81.8 | 81.1 | 71.9 (-) | 77.8 (-) |
| m1 | 84.5 (+) | 84.0 (+) | 83.0 | 72.8 (-) | 79.6 (-) |
| pass2 | 83.6 (+) | 84.0 (+) | 82.8 | 74.9 (-) | 79.1 (-) |
| tiles | 84.9 (+) | 85.3 (+) | 83.7 (+) | 76.0 (-) | 81.1 |
| fill | 82.3 | 82.6 | 81.9 | 74.4 (-) | 80.2 (-) |

## All metrics, with 95% interval of the difference to baseline

| Pipeline | Objects found | IDs/obj | Purity old | Purity strict | Precision old | Precision strict | Recall | Unscorable | Not judged | Edges/scene | VLM calls/frame |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base+waft | 81.7 | 3.98 | 97.9 | 96.5 | 45.1 | 30.9 | 22.3 | 48.1 | 36.2 | 459 | 1.96 |
| base+gap8 | 81.8<br>[-0.6, +0.9] | 3.65<br>[-0.38, -0.19] | 96.5<br>[-1.8, -0.9] | 94.0<br>[-2.9, -1.7] | 41.1<br>[-6.6, -2.5] | 30.2<br>[-2.7, -0.1] | 22.2<br>[-1.6, +0.2] | 46.2<br>[-3.1, -0.3] | 35.8<br>[-2.0, +1.1] | 445 | 1.97 |
| base+m2 | 81.1<br>[-1.1, +0.9] | 2.66<br>[-1.47, -0.94] | 86.8<br>[-14.8, -9.1] | 86.0<br>[-13.6, -9.6] | 35.1<br>[-12.3, -8.1] | 26.3<br>[-8.3, -2.3] | 22.5<br>[-1.3, +1.8] | 42.2<br>[-7.0, -2.3] | 30.7<br>[-7.1, -0.9] | 448 | 4.69 |
| base+dino | 71.9<br>[-11.2, -6.0] | 1.46<br>[-2.83, -1.64] | 81.8<br>[-19.7, -12.9] | 74.0<br>[-26.9, -17.1] | 23.3<br>[-23.6, -13.7] | 20.6<br>[-13.4, -5.9] | 19.6<br>[-4.6, -0.8] | 26.7<br>[-25.7, -3.7] | 19.1<br>[-21.4, -2.0] | 345 | 1.97 |
| base+dino_vlm | 77.8<br>[-6.3, -2.8] | 1.81<br>[-2.45, -1.42] | 83.2<br>[-18.6, -12.6] | 81.8<br>[-20.2, -13.0] | 31.4<br>[-18.4, -12.0] | 25.5<br>[-11.1, -4.3] | 21.5<br>[-4.4, -0.2] | 39.8<br>[-11.6, -4.0] | 30.2<br>[-7.9, -2.3] | 400 | 5.03 |
| m1+waft | 84.5<br>[+1.2, +3.5] | 4.03<br>[-0.05, +0.10] | 96.2<br>[-2.2, -1.4] | 92.7<br>[-4.3, -2.9] | 41.7<br>[-6.0, -0.7] | 26.3<br>[-6.2, -2.4] | 25.8<br>[+1.0, +4.2] | 48.5<br>[-0.4, +2.8] | 32.8<br>[-4.7, +1.5] | 562 | 2.92 |
| m1+gap8 | 84.0<br>[+1.1, +3.0] | 3.67<br>[-0.38, -0.18] | 94.9<br>[-4.0, -2.5] | 90.8<br>[-6.8, -4.6] | 38.1<br>[-11.3, -5.7] | 25.1<br>[-8.6, -5.1] | 25.1<br>[+0.9, +3.3] | 47.3<br>[-2.2, +2.8] | 32.2<br>[-6.0, +1.5] | 550 | 2.92 |
| m1+m2 | 83.0<br>[-0.9, +2.2] | 2.70<br>[-1.42, -0.91] | 86.1<br>[-14.5, -10.1] | 83.3<br>[-15.8, -12.4] | 32.7<br>[-15.3, -11.1] | 22.8<br>[-10.7, -7.2] | 25.1<br>[-0.1, +3.4] | 43.8<br>[-6.1, +1.9] | 28.8<br>[-10.1, +1.2] | 542 | 5.17 |
| m1+dino | 72.8<br>[-11.3, -4.9] | 1.45<br>[-2.84, -1.65] | 80.9<br>[-20.0, -13.4] | 71.3<br>[-29.2, -18.6] | 23.1<br>[-25.6, -16.4] | 20.0<br>[-16.5, -8.8] | 21.5<br>[-3.6, +0.8] | 26.1<br>[-25.7, -4.7] | 17.1<br>[-22.5, -4.8] | 399 | 2.91 |
| m1+dino_vlm | 79.6<br>[-4.2, -1.2] | 1.90<br>[-2.35, -1.37] | 82.0<br>[-19.6, -13.6] | 79.2<br>[-21.1, -16.1] | 30.5<br>[-22.4, -11.9] | 23.5<br>[-14.3, -5.5] | 23.9<br>[-2.9, +2.4] | 41.2<br>[-11.4, -2.6] | 29.3<br>[-9.2, -1.4] | 487 | 5.55 |
| pass2+waft | 83.6<br>[+0.7, +2.7] | 4.09<br>[+0.09, +0.20] | 98.2<br>[-0.0, +0.7] | 96.4<br>[-0.2, +0.2] | 45.8<br>[-0.7, +2.3] | 30.3<br>[-2.7, -0.1] | 23.2<br>[-0.2, +1.5] | 48.8<br>[+0.0, +2.2] | 35.9<br>[-1.3, +1.0] | 482 | 2.98 |
| pass2+gap8 | 84.0<br>[+0.8, +3.4] | 3.77<br>[-0.27, -0.04] | 96.3<br>[-2.1, -1.1] | 93.8<br>[-3.1, -1.9] | 40.8<br>[-5.3, -1.8] | 28.5<br>[-5.3, -1.9] | 22.8<br>[+0.1, +1.4] | 47.3<br>[-1.7, +2.5] | 34.9<br>[-2.8, +1.3] | 468 | 2.98 |
| pass2+m2 | 82.8<br>[+0.0, +3.2] | 2.85<br>[-1.26, -0.76] | 87.4<br>[-14.3, -8.4] | 85.7<br>[-14.3, -9.6] | 34.5<br>[-13.2, -9.1] | 25.6<br>[-9.4, -3.6] | 23.3<br>[+0.5, +2.6] | 41.6<br>[-7.8, -2.7] | 29.7<br>[-8.4, -1.1] | 475 | 6.03 |
| pass2+dino | 74.9<br>[-9.0, -3.1] | 1.55<br>[-2.73, -1.56] | 81.8<br>[-19.8, -13.0] | 73.7<br>[-27.5, -17.1] | 23.0<br>[-25.4, -16.2] | 19.9<br>[-16.6, -9.3] | 20.7<br>[-4.6, -0.4] | 25.5<br>[-26.6, -5.7] | 16.6<br>[-23.5, -6.1] | 376 | 2.98 |
| pass2+dino_vlm | 79.1<br>[-5.1, -0.9] | 1.94<br>[-2.30, -1.32] | 84.7<br>[-16.7, -11.0] | 82.3<br>[-19.0, -12.7] | 32.3<br>[-18.7, -10.6] | 25.6<br>[-12.3, -3.8] | 22.8<br>[-3.3, +1.2] | 40.8<br>[-10.0, -3.8] | 30.6<br>[-7.1, -3.2] | 440 | 6.44 |
| tiles+waft | 84.9<br>[+1.3, +3.7] | 4.28<br>[+0.19, +0.34] | 98.1<br>[-0.0, +0.3] | 96.7<br>[-0.1, +0.5] | 45.4<br>[-0.5, +1.9] | 27.6<br>[-4.6, -2.5] | 24.0<br>[+1.4, +3.3] | 51.7<br>[+1.3, +5.0] | 36.6<br>[-1.2, +1.2] | 542 | 5.97 |
| tiles+gap8 | 85.3<br>[+2.0, +4.1] | 3.94<br>[-0.10, +0.07] | 96.5<br>[-1.9, -0.9] | 94.1<br>[-3.1, -1.6] | 39.6<br>[-6.9, -2.6] | 25.1<br>[-7.6, -3.5] | 23.2<br>[+0.5, +2.4] | 50.4<br>[-1.4, +5.2] | 35.2<br>[-2.9, +2.0] | 535 | 5.97 |
| tiles+m2 | 83.7<br>[+0.5, +3.0] | 3.02<br>[-1.11, -0.62] | 87.5<br>[-13.7, -8.8] | 86.4<br>[-12.4, -9.4] | 34.1<br>[-13.2, -8.2] | 23.6<br>[-9.4, -5.1] | 24.3<br>[+1.4, +4.6] | 45.9<br>[-4.4, -1.5] | 32.1<br>[-5.4, -2.0] | 556 | 9.31 |
| tiles+dino | 76.0<br>[-8.5, -3.8] | 1.61<br>[-2.66, -1.55] | 82.2<br>[-19.6, -12.3] | 73.6<br>[-28.7, -16.4] | 21.4<br>[-27.7, -17.0] | 18.2<br>[-17.1, -9.9] | 20.4<br>[-4.7, -0.5] | 27.9<br>[-26.2, -3.7] | 18.6<br>[-21.7, -2.5] | 432 | 5.98 |
| tiles+dino_vlm | 81.1<br>[-2.6, +0.5] | 2.01<br>[-2.24, -1.23] | 83.6<br>[-18.0, -12.3] | 82.7<br>[-18.8, -12.4] | 31.7<br>[-17.0, -11.1] | 23.6<br>[-10.4, -6.1] | 23.4<br>[-0.1, +2.4] | 43.5<br>[-8.1, +1.0] | 31.2<br>[-7.2, +0.9] | 494 | 9.68 |
| fill+waft | 82.3<br>[+0.0, +0.8] | 3.99<br>[-0.02, +0.08] | 98.2<br>[+0.1, +0.4] | 96.0<br>[-1.5, -0.2] | 44.5<br>[-2.8, +0.7] | 28.8<br>[-3.3, -1.0] | 24.6<br>[+0.5, +3.3] | 50.5<br>[+1.0, +3.5] | 37.0<br>[-0.2, +3.1] | 540 | 1.98 |
| fill+gap8 | 82.6<br>[+0.0, +1.4] | 3.70<br>[-0.33, -0.14] | 96.6<br>[-1.7, -0.9] | 93.4<br>[-4.3, -2.5] | 40.9<br>[-7.2, -2.5] | 27.0<br>[-6.0, -1.3] | 24.3<br>[-0.5, +2.5] | 50.3<br>[+0.5, +3.2] | 36.4<br>[-0.7, +3.6] | 534 | 1.98 |
| fill+m2 | 81.9<br>[-0.6, +1.7] | 2.90<br>[-1.23, -0.69] | 88.6<br>[-12.3, -7.5] | 85.4<br>[-14.3, -10.1] | 33.5<br>[-15.3, -9.0] | 23.1<br>[-11.0, -6.8] | 24.3<br>[-0.7, +2.5] | 46.9<br>[-3.0, +1.8] | 33.2<br>[-4.2, +1.0] | 582 | 5.05 |
| fill+dino | 74.4<br>[-10.4, -4.1] | 1.62<br>[-2.67, -1.48] | 80.9<br>[-20.3, -12.9] | 69.2<br>[-32.7, -19.4] | 20.7<br>[-29.8, -17.5] | 17.3<br>[-19.1, -11.3] | 21.7<br>[-4.8, +1.3] | 27.9<br>[-25.0, -2.1] | 17.8<br>[-22.4, -2.5] | 487 | 1.99 |
| fill+dino_vlm | 80.2<br>[-3.3, -0.4] | 2.02<br>[-2.25, -1.16] | 84.8<br>[-16.3, -11.3] | 81.4<br>[-20.1, -13.6] | 31.8<br>[-19.5, -11.0] | 23.4<br>[-13.0, -6.1] | 25.3<br>[-0.1, +3.6] | 45.4<br>[-4.9, -0.2] | 32.7<br>[-4.7, -0.3] | 552 | 5.44 |

## Coverage per scene

| Scene | Objects graded | Objects in scene | Frames |
|---|---|---|---|
| apartment_0 | 131 | 258 | 286 |
| apartment_1 | 65 | 62 | 134 |
| apartment_2 | 75 | 92 | 140 |
| frl_apartment_0 | 131 | 171 | 270 |
| frl_apartment_1 | 127 | 161 | 270 |
| frl_apartment_2 | 138 | 158 | 296 |
| frl_apartment_3 | 135 | 186 | 322 |
| frl_apartment_4 | 141 | 178 | 316 |
| frl_apartment_5 | 142 | 176 | 260 |
| hotel_0 | 55 | 81 | 127 |
| office_0 | 21 | 28 | 128 |
| office_1 | 19 | 23 | 132 |
| office_2 | 28 | 39 | 128 |
| office_3 | 43 | 48 | 131 |
| office_4 | 21 | 27 | 126 |
| room_0 | 57 | 50 | 129 |
| room_1 | 33 | 34 | 137 |
| room_2 | 42 | 37 | 136 |
| total | 1404 | 1809 | 3468 |

## Known limits

- The best pipeline was picked on the same 18 scenes it is measured on: there is no held-out split, so treat it as a suggestion.
- Many comparisons and no multiple-testing correction: some marks can be chance, especially small differences.
- Camera paths cover each scene only partly: 1404 of 1809 objects are visible enough to be graded (at least 1,500 px in at least 2 frames); nothing upstairs.
- The path planner uses ground-truth labels to decide where to walk. The graded pipeline never sees them.
- Old rule: edges touching unannotated or unmatched objects are not scored. Strict rule: they count as wrong where judgeable.
- m1+dino first failed on a bug (masks added by M1 had no DINOv2 embedding); it was fixed in src/graph_run.py and all 18 scenes were run with the fix.
- Replica labels some real objects "undefined" (e.g. the large table in office_4). They are ignored by the grader: 4.7% of pixels on average, 11-20% in office_0, office_1, office_2 and office_4.
- Masks the VLM calls floor or wall can match a real object such as a rug or blinds and are then scored: 10.6% of the baseline's scored relations, right 23% of the time against 48% for the rest.
- 95% intervals: paired bootstrap over spaces, with the 6 frl_apartment scenes as one space.

Stage 1 (detection): evals/vlm_sam_eval/results_replica/results.md. Stage 2 (tracking): evals/permanence_eval/results_replica/results.md.

Revised rules (rug/mat, plants) and group precision: evals/graph_eval/results/replica_regrade.md.
