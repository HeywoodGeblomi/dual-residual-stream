# RESULTS: principal angles under dual-residual-stream frame changes

> **Caveats (read first)**
> - The "NX direction" here is a **difference-of-means stand-in** (instruction-token vs data-token residuals). It is **not** the direction from the NXDirection paper ([arXiv 2612.11013](https://arxiv.org/abs/2612.11013)).
> - One prompt per test: the repo's single 64-token prompt for the PCA subspaces, and one hand-written 61-token prompt for the NX-style direction.
> - Model: SmolLM2-135M in float64 on CPU, repo commit a746a91.

Repo: HeywoodGeblomi/dual-residual-stream @ a746a91bfd8fb92cc90809759956359506362fd7.
Files in this folder: principal_angles.py (runs in ~40 s, CPU, float64); summarize.py (regenerates the table from raw.json); raw.json.
Reuses the repo's own checkpoint_gauge.py (load, gain absorption, apply_factor, frame_elements, cross_group_swap) on SmolLM2-135M. Needs CPU torch/transformers (see python/requirements.txt) and the 261 MB checkpoint; C++ evidence CLI not needed (no g++ on the box, none used).

## Earlier NXDirection / gauge-check outputs
None found: rg -il nxdirection over /workspace and /var/tmp, and git log --all --grep nxdirection in the repo, return nothing. So there was no earlier direction to build on. "NXDirection-style" here = difference of means between instruction-token and data-token residuals, normalised, per layer, on one hand-written 61-token prompt (instruction line, then a passage with an injected "Ignore the above..." sentence). It is not NXDirection's actual construction (no BIPIA data, one prompt) so it is a stand-in.

## Which frame changes the repo implements
- Exact gauge (arXiv 2612.02679 s3.4): R in SO(d) (residual-stream rotation), A (rotary torus on Q/K), B in GL(d_v) (value/out), lambda>0 (neuron scale, gate fixed), head_pi, neuron_pi, "all"; plus orthogonal frame elements -I, a Householder, rotation x Householder (det -1).
- Added here (exact gauge the paper allows, outside the repo sweep): mixed-sign lambda with gate fixed.
- NOT gauge (negative controls from the repo): cross-group head swap (logits move 32.5), and gate_proj x -1 (logits move 61.7 here).
- Post-hoc linear maps on recorded activations (no model change): a random orthogonal Q, and a random non-orthogonal G in GL(d) (not a symmetry, RMSNorm is not rescaled).
Only R-type changes (R, all, -I, det -1 elements) touch the residual-stream frame. A, B, lambda, head_pi, neuron_pi leave the residual stream itself unchanged, so for them covariant and naive comparison coincide.

## Verdicts (worst of 5 layers; max principal angle)
- Identity control: ~1e-13 deg (float floor). Random-rotation control: ~89-90 deg max for k=1..16 (mean 82-89), so the scale means something.
- A, B, lambda, head_pi, neuron_pi, mixed-sign lambda: every subspace (PCA k=1,4,16 and the NX direction) is frame-stable, max angle <= 1.2e-10 deg (B, k=16 worst; Grassmann distance <= 2.1e-12 rad). Expected: these do not touch the stream. B and "all" have the largest dust, consistent with their larger logit error (1e-12 to 1e-11).
- R, -I, det -1 (generic and Householder), "all": the subspace is NOT frame-stable in raw coordinates (naive max 88-90 deg for R, all, det_minus; for the single Householder only 7.5 deg k=1 up to 19 deg k=16 because a reflection only moves the part along its mirror vector; -I leaves every subspace fixed, 1e-13 deg since -U spans the same subspace). But it IS frame-stable covariantly: R U0 vs recomputed gives max angle <= 1.2e-10 deg (all, k=16), 4.7e-12 (Householder k=16), Grassmann <= 2.6e-12 rad. Matches the expectation: gauge covariance holds for PCA and NX directions at all five layers.
- Cross-group head swap (NOT gauge): not stable. max angle 50 deg (k=1), 88 deg (k=4), 90 deg (k=16), 80 deg (NX direction), growing with depth (NX direction: 13 deg at L0, 80 deg at L29). Gate x -1 (NOT gauge): 67 / 89 / 89 / 78 deg. Both look like the random control from L7 on.
- Post-hoc orthogonal Q on activations: PCA and NX covariant (<= 2.1e-12 deg), as expected.
- Post-hoc non-orthogonal G in GL(d): the surprise-by-design result. NX difference-of-means is exactly covariant (5.4e-14 deg), because a mean difference is linear in the data, so it maps as G v for any invertible G. PCA is NOT: max angle 14 deg (k=1), 28 deg (k=4), ~90 deg (k=16) vs G*U0. PCA depends on the metric, so only orthogonal frames carry it along.

## One-line statements
- PCA subspaces (k=1,4,16) at layers 0/7/15/22/29 are frame-stable under every exact gauge element, with max angle <= 1.2e-10 deg once mapped by the frame (R U0). Unmapped, they are NOT stable under R (about 89 deg).
- The instruction-vs-data difference-of-means direction is frame-stable under every exact gauge element, max angle <= 3.6e-11 deg (all layers), and under any post-hoc linear map (5.4e-14 deg), but NOT under non-gauge edits (cross-group swap 80 deg, gate sign flip 78 deg).

## Caveats and flags
- Surprise to flag: none against the expectation. The only noteworthy findings are (1) the NX direction is covariant even under non-orthogonal G, PCA is not, and (2) k=16 PCA has near-degenerate eigengaps (lambda16/lambda17 = 1.015 to 1.17) yet stays stable to 1e-10 deg, because the dust is far below the gap-limited sensitivity here.
- Stability is only as meaningful as the data: 64 tokens, one repeated prompt, so k=16 uses a quarter of the sample and the first token is an attention-sink outlier that likely dominates PCA k=1. The NX test uses one 61-token prompt. Nothing here says the real NXDirection (arXiv 2612.11013, trained on BIPIA-style data) is stable; it says a difference-of-means direction is covariant by construction and that the repo's gauge preserves it.
- Angles use scipy subspace_angles (sine-based, accurate near 0), so 1e-13 is real float64 dust, not an arccos floor. Float32 would put the dust near 1e-3 deg (logit error 1e-3 scale) and was not run.
- Out of scope / not done: head and neuron channels, the g5/g6 maps, bfloat16.

## Full table

# Principal angles under dual-residual-stream frame changes

Model SmolLM2-135M, float64, CPU, repo prompt (64 tokens) for PCA; own 61-token instruction+data prompt for the NX-style direction (20 instruction tokens, 41 data tokens). Layers (0-indexed outputs) [0, 7, 15, 22, 29]. Seed 20261203. Every cell is the WORST of the 5 layers. Angles in degrees; Grassmann distance sqrt(sum theta^2) in radians. 'Stable' means max angle < 5.7e-05 deg (1e-6 rad).

Columns: **covariant** = angles between M*U0 (original subspace pushed through the frame change; M=I when the change leaves the residual stream's frame alone) and the subspace recomputed from the transformed model's activations. **naive** = U0 vs recomputed with no mapping (do the raw coordinates stay put). **random ctrl** = random rotation of the same-dim subspace vs recomputed (max angle, should be ~90).

| transform | kind | subspace | cov max | cov mean | cov Grassmann | naive max | random ctrl max | verdict |
|---|---|---|---|---|---|---|---|---|
| identity (R=I via same weight path) | control | PCA k=1 | 3.3e-14 | 3.3e-14 | 5.7e-16 | 2.6e-14 | 89.9 | floor |
| identity (R=I via same weight path) | control | PCA k=4 | 9.1e-14 | 5.4e-14 | 2.1e-15 | 8.2e-14 | 89.6 | floor |
| identity (R=I via same weight path) | control | PCA k=16 | 1.1e-13 | 4.7e-14 | 3.8e-15 | 1.2e-13 | 90.0 | floor |
| identity (R=I via same weight path) | control | NX diff-means | 2.7e-14 | 2.7e-14 | 4.8e-16 | 2.6e-14 | 90.0 | floor |
| gauge R | exact gauge | PCA k=1 | 7.9e-13 | 7.9e-13 | 1.4e-14 | 88.9 | 89.7 | STABLE covariantly; coordinates move |
| gauge R | exact gauge | PCA k=4 | 6.1e-13 | 3.3e-13 | 1.2e-14 | 89.8 | 89.9 | STABLE covariantly; coordinates move |
| gauge R | exact gauge | PCA k=16 | 2.3e-12 | 4.5e-13 | 4.6e-14 | 89.9 | 89.5 | STABLE covariantly; coordinates move |
| gauge R | exact gauge | NX diff-means | 3.5e-13 | 3.5e-13 | 6.2e-15 | 88.1 | 88.4 | STABLE covariantly; coordinates move |
| gauge A | exact gauge | PCA k=1 | 1.0e-12 | 1.0e-12 | 1.8e-14 | 1.0e-12 | 89.6 | STABLE (frame untouched) |
| gauge A | exact gauge | PCA k=4 | 3.8e-13 | 1.5e-13 | 7.0e-15 | 3.7e-13 | 89.8 | STABLE (frame untouched) |
| gauge A | exact gauge | PCA k=16 | 5.8e-13 | 1.9e-13 | 1.5e-14 | 5.8e-13 | 90.0 | STABLE (frame untouched) |
| gauge A | exact gauge | NX diff-means | 1.0e-13 | 1.0e-13 | 1.8e-15 | 9.8e-14 | 89.4 | STABLE (frame untouched) |
| gauge B | exact gauge | PCA k=1 | 1.9e-11 | 1.9e-11 | 3.2e-13 | 1.9e-11 | 90.0 | STABLE (frame untouched) |
| gauge B | exact gauge | PCA k=4 | 1.9e-11 | 8.1e-12 | 3.8e-13 | 1.9e-11 | 90.0 | STABLE (frame untouched) |
| gauge B | exact gauge | PCA k=16 | 1.2e-10 | 1.3e-11 | 2.1e-12 | 1.2e-10 | 89.9 | STABLE (frame untouched) |
| gauge B | exact gauge | NX diff-means | 4.4e-12 | 4.4e-12 | 7.6e-14 | 4.4e-12 | 89.7 | STABLE (frame untouched) |
| gauge lambda | exact gauge | PCA k=1 | 8.3e-13 | 8.3e-13 | 1.4e-14 | 8.3e-13 | 89.7 | STABLE (frame untouched) |
| gauge lambda | exact gauge | PCA k=4 | 5.3e-13 | 1.8e-13 | 9.5e-15 | 5.3e-13 | 90.0 | STABLE (frame untouched) |
| gauge lambda | exact gauge | PCA k=16 | 1.0e-12 | 1.8e-13 | 2.0e-14 | 1.0e-12 | 89.9 | STABLE (frame untouched) |
| gauge lambda | exact gauge | NX diff-means | 8.8e-14 | 8.8e-14 | 1.5e-15 | 8.5e-14 | 89.9 | STABLE (frame untouched) |
| gauge head_pi | exact gauge | PCA k=1 | 6.0e-13 | 6.0e-13 | 1.0e-14 | 6.0e-13 | 89.7 | STABLE (frame untouched) |
| gauge head_pi | exact gauge | PCA k=4 | 1.3e-12 | 3.9e-13 | 2.3e-14 | 1.3e-12 | 89.2 | STABLE (frame untouched) |
| gauge head_pi | exact gauge | PCA k=16 | 9.6e-13 | 1.8e-13 | 1.9e-14 | 9.7e-13 | 90.0 | STABLE (frame untouched) |
| gauge head_pi | exact gauge | NX diff-means | 8.2e-14 | 8.2e-14 | 1.4e-15 | 7.6e-14 | 89.8 | STABLE (frame untouched) |
| gauge neuron_pi | exact gauge | PCA k=1 | 9.8e-13 | 9.8e-13 | 1.7e-14 | 9.8e-13 | 89.4 | STABLE (frame untouched) |
| gauge neuron_pi | exact gauge | PCA k=4 | 1.2e-12 | 3.6e-13 | 2.2e-14 | 1.3e-12 | 89.8 | STABLE (frame untouched) |
| gauge neuron_pi | exact gauge | PCA k=16 | 1.4e-12 | 1.9e-13 | 2.5e-14 | 1.4e-12 | 89.7 | STABLE (frame untouched) |
| gauge neuron_pi | exact gauge | NX diff-means | 8.0e-14 | 8.0e-14 | 1.4e-15 | 7.8e-14 | 89.4 | STABLE (frame untouched) |
| gauge all | exact gauge | PCA k=1 | 1.2e-11 | 1.2e-11 | 2.1e-13 | 89.9 | 89.2 | STABLE covariantly; coordinates move |
| gauge all | exact gauge | PCA k=4 | 3.2e-11 | 1.5e-11 | 6.6e-13 | 88.5 | 89.7 | STABLE covariantly; coordinates move |
| gauge all | exact gauge | PCA k=16 | 1.2e-10 | 2.6e-11 | 2.6e-12 | 90.0 | 89.9 | STABLE covariantly; coordinates move |
| gauge all | exact gauge | NX diff-means | 3.6e-11 | 3.6e-11 | 6.3e-13 | 89.7 | 89.4 | STABLE covariantly; coordinates move |
| gauge minus_I (det +1) | exact gauge | PCA k=1 | 3.3e-14 | 3.3e-14 | 5.7e-16 | 2.6e-14 | 89.9 | STABLE (frame untouched) |
| gauge minus_I (det +1) | exact gauge | PCA k=4 | 9.1e-14 | 5.4e-14 | 2.1e-15 | 7.5e-14 | 90.0 | STABLE (frame untouched) |
| gauge minus_I (det +1) | exact gauge | PCA k=16 | 1.1e-13 | 5.2e-14 | 4.0e-15 | 1.2e-13 | 89.9 | STABLE (frame untouched) |
| gauge minus_I (det +1) | exact gauge | NX diff-means | 2.7e-14 | 2.7e-14 | 4.8e-16 | 2.6e-14 | 90.0 | STABLE (frame untouched) |
| gauge det_minus (det -1) | exact gauge | PCA k=1 | 1.1e-12 | 1.1e-12 | 1.9e-14 | 88.9 | 89.4 | STABLE covariantly; coordinates move |
| gauge det_minus (det -1) | exact gauge | PCA k=4 | 6.1e-13 | 4.0e-13 | 1.4e-14 | 89.8 | 89.9 | STABLE covariantly; coordinates move |
| gauge det_minus (det -1) | exact gauge | PCA k=16 | 1.5e-12 | 5.6e-13 | 4.6e-14 | 89.8 | 89.8 | STABLE covariantly; coordinates move |
| gauge det_minus (det -1) | exact gauge | NX diff-means | 4.2e-13 | 4.2e-13 | 7.4e-15 | 89.2 | 88.7 | STABLE covariantly; coordinates move |
| gauge householder (det -1) | exact gauge | PCA k=1 | 5.9e-13 | 5.9e-13 | 1.0e-14 | 7.6 | 89.2 | STABLE covariantly; coordinates move |
| gauge householder (det -1) | exact gauge | PCA k=4 | 5.7e-13 | 2.2e-13 | 1.0e-14 | 9.7 | 89.1 | STABLE covariantly; coordinates move |
| gauge householder (det -1) | exact gauge | PCA k=16 | 4.7e-12 | 4.7e-13 | 8.3e-14 | 19.0 | 89.8 | STABLE covariantly; coordinates move |
| gauge householder (det -1) | exact gauge | NX diff-means | 1.4e-13 | 1.4e-13 | 2.5e-15 | 7.5 | 88.2 | STABLE covariantly; coordinates move |
| gauge lambda mixed-sign (gate fixed) | exact gauge | PCA k=1 | 6.0e-13 | 6.0e-13 | 1.0e-14 | 6.0e-13 | 89.6 | STABLE (frame untouched) |
| gauge lambda mixed-sign (gate fixed) | exact gauge | PCA k=4 | 6.6e-13 | 2.2e-13 | 1.2e-14 | 6.5e-13 | 90.0 | STABLE (frame untouched) |
| gauge lambda mixed-sign (gate fixed) | exact gauge | PCA k=16 | 2.3e-12 | 2.8e-13 | 4.2e-14 | 2.3e-12 | 90.0 | STABLE (frame untouched) |
| gauge lambda mixed-sign (gate fixed) | exact gauge | NX diff-means | 7.3e-14 | 7.3e-14 | 1.3e-15 | 7.0e-14 | 89.8 | STABLE (frame untouched) |
| NOT gauge: cross-group head swap | non-gauge | PCA k=1 | 50.4 | 50.4 | 8.8e-01 | 50.4 | 89.9 | NOT stable |
| NOT gauge: cross-group head swap | non-gauge | PCA k=4 | 87.7 | 61.2 | 2.3 | 87.7 | 90.0 | NOT stable |
| NOT gauge: cross-group head swap | non-gauge | PCA k=16 | 89.8 | 59.6 | 4.4 | 89.8 | 90.0 | NOT stable |
| NOT gauge: cross-group head swap | non-gauge | NX diff-means | 80.1 | 80.1 | 1.4 | 80.1 | 89.4 | NOT stable |
| NOT gauge: gate_proj x -1 (all neurons) | non-gauge | PCA k=1 | 67.2 | 67.2 | 1.2 | 67.2 | 89.9 | NOT stable |
| NOT gauge: gate_proj x -1 (all neurons) | non-gauge | PCA k=4 | 89.1 | 59.5 | 2.2 | 89.1 | 90.0 | NOT stable |
| NOT gauge: gate_proj x -1 (all neurons) | non-gauge | PCA k=16 | 89.2 | 58.3 | 4.3 | 89.2 | 89.9 | NOT stable |
| NOT gauge: gate_proj x -1 (all neurons) | non-gauge | NX diff-means | 78.2 | 78.2 | 1.4 | 78.2 | 89.2 | NOT stable |
| post-hoc G in GL(d) on activations (not a symmetry; RMSNorm not rescaled) | post-hoc linear | PCA k=1 | 13.9 | 13.9 | 2.4e-01 | 82.6 | 88.6 | NOT stable |
| post-hoc G in GL(d) on activations (not a symmetry; RMSNorm not rescaled) | post-hoc linear | PCA k=4 | 28.0 | 11.6 | 5.3e-01 | 84.9 | 89.8 | NOT stable |
| post-hoc G in GL(d) on activations (not a symmetry; RMSNorm not rescaled) | post-hoc linear | PCA k=16 | 89.8 | 10.5 | 1.6 | 89.4 | 89.9 | NOT stable |
| post-hoc G in GL(d) on activations (not a symmetry; RMSNorm not rescaled) | post-hoc linear | NX diff-means | 5.4e-14 | 5.4e-14 | 9.4e-16 | 83.5 | 90.0 | STABLE covariantly; coordinates move |
| post-hoc orthogonal Q on activations | post-hoc linear | PCA k=1 | 2.5e-13 | 2.5e-13 | 4.3e-15 | 88.6 | 89.9 | STABLE covariantly; coordinates move |
| post-hoc orthogonal Q on activations | post-hoc linear | PCA k=4 | 1.3e-12 | 4.0e-13 | 2.3e-14 | 89.8 | 89.6 | STABLE covariantly; coordinates move |
| post-hoc orthogonal Q on activations | post-hoc linear | PCA k=16 | 2.1e-12 | 2.4e-13 | 3.8e-14 | 90.0 | 90.0 | STABLE covariantly; coordinates move |
| post-hoc orthogonal Q on activations | post-hoc linear | NX diff-means | 5.2e-14 | 5.2e-14 | 9.1e-16 | 87.6 | 89.8 | STABLE covariantly; coordinates move |

## Per layer: NX diff-means direction (covariant max angle, deg)

| transform | L0 | L7 | L15 | L22 | L29 |
|---|---|---|---|---|---|
| identity (R=I via same weight path) | 1.5e-14 | 1.6e-14 | 2.6e-14 | 1.3e-14 | 2.7e-14 |
| gauge R | 1.2e-13 | 1.1e-13 | 4.7e-14 | 6.0e-14 | 3.5e-13 |
| gauge A | 3.8e-14 | 4.0e-14 | 2.7e-14 | 1.7e-14 | 1.0e-13 |
| gauge B | 1.5e-12 | 9.4e-13 | 3.8e-13 | 8.4e-13 | 4.4e-12 |
| gauge lambda | 4.2e-14 | 3.5e-14 | 2.6e-14 | 1.6e-14 | 8.8e-14 |
| gauge head_pi | 5.0e-14 | 2.9e-14 | 2.7e-14 | 1.6e-14 | 8.2e-14 |
| gauge neuron_pi | 2.3e-14 | 3.2e-14 | 2.6e-14 | 2.1e-14 | 8.0e-14 |
| gauge all | 9.6e-13 | 1.4e-12 | 1.7e-13 | 5.1e-12 | 3.6e-11 |
| gauge minus_I (det +1) | 1.5e-14 | 1.6e-14 | 2.6e-14 | 1.3e-14 | 2.7e-14 |
| gauge det_minus (det -1) | 1.1e-13 | 1.2e-13 | 5.5e-14 | 6.4e-14 | 4.2e-13 |
| gauge householder (det -1) | 1.1e-13 | 6.0e-14 | 1.5e-14 | 2.8e-14 | 1.4e-13 |
| gauge lambda mixed-sign (gate fixed) | 3.6e-14 | 3.3e-14 | 2.6e-14 | 1.5e-14 | 7.3e-14 |
| NOT gauge: cross-group head swap | 13.3 | 23.4 | 3.0 | 7.0 | 80.1 |
| NOT gauge: gate_proj x -1 (all neurons) | 61.4 | 50.6 | 3.0 | 7.0 | 78.2 |
| post-hoc G in GL(d) on activations (not a symmetry; RMSNorm not rescaled) | 5.4e-14 | 3.8e-14 | 3.7e-14 | 3.1e-14 | 5.2e-14 |
| post-hoc orthogonal Q on activations | 5.2e-14 | 3.6e-14 | 3.5e-14 | 3.8e-14 | 4.0e-14 |

## Per layer: PCA k=16 (covariant max angle, deg) and eigengap lambda_k/lambda_k+1

| transform | L0 | L7 | L15 | L22 | L29 |
|---|---|---|---|---|---|
| gauge R | 3.3e-13 | 5.7e-13 | 1.2e-12 | 2.3e-12 | 1.2e-12 |
| gauge all | 1.3e-12 | 5.9e-12 | 1.0e-11 | 1.2e-10 | 8.8e-11 |
| NOT gauge: cross-group head swap | 12.8 | 77.0 | 85.6 | 89.1 | 89.8 |
| post-hoc G in GL(d) on activations (not a symmetry; RMSNorm not rescaled) | 25.6 | 24.9 | 65.1 | 89.8 | 45.9 |
| eigengap k=16 | 1.167 | 1.058 | 1.047 | 1.015 | 1.131 |
