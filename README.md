# dual-residual-stream

The Secondary Parity dual-evidence primitive, run on transformer residual-stream channels, with a gauge check from [arXiv:2612.02679](https://arxiv.org/abs/2612.02679) (*Identifiability of LLaMA-style decoders*).

The primitive is unchanged. It still answers, for one ordered 1-D array: do classical disorder and even-indexed event parity (σ_Δ) jointly confirm, and if so which talent (T1, T2, T3) is suggested. This repository chooses how that 1-D array is cut out of a residual stream, a head output, or an MLP neuron, and checks which of those cuts survive the decoder's gauge group. The geometric reading is [docs/geometric-audit.md](docs/geometric-audit.md).

## Source

Copied from [HeywoodGeblomi/dual-residual](https://github.com/HeywoodGeblomi/dual-residual) at

```
9f3c56a11f4c3a4d32d6533b599ad1234e7cfe64
```

(`Merge pull request #8 from HeywoodGeblomi/tater-fails-2026-11-24`, 2026-12-01).

The measurement headers and the upstream verification suite under `legacy/` are verbatim. Nothing here is pushed back to that repository. Upstream history was not merged: that tree is a large validation corpus around the same primitive, and this repository is the channel rebuild. The commit above is the source of the copied files.

## Layout

```
docs/geometric-audit.md            which readings are constant on the gauge orbit
legacy/dual_residual.hpp            1-D primitive (classical, σ_Δ, confirmed, T1/T2/T3)
legacy/dual_residual_prod.hpp       null and size guards, then the primitive
legacy/dual_residual_relational.hpp names only: from/with/to/in
legacy/tests/                       upstream suite, unmodified
legacy/verify/expected_results.json goldens the legacy repro test pins
include/drs/linalg.hpp              row-major helpers for the toy decoder
include/drs/decoder.hpp             tiny LLaMA-style decoder and its trace
include/drs/gauge.hpp               gauge action, arXiv:2612.02679 §3.4
include/drs/channel.hpp             raw and frame-free series, then the primitive
tests/test_legacy_repro.cpp         legacy path on the upstream vectors
tests/test_invariance.cpp           gauge laws and the invariance tables
tests/test_sigma_negation.cpp       negation of σ_Δ, pinned to the legacy definition
tests/test_orthogonal_frame.cpp     det -1 frames and -I on the toy decoder
tests/test_g5_g6.cpp                (g5) logit shift and (g6) global scale
python/checkpoint_gauge.py          optional real-checkpoint gauge (not in make test)
tools/series_evidence.cpp           batches the legacy primitive for that script
Makefile
```

## Measurement

`dual_residual::evidence` is the definition. In short, from `legacy/dual_residual.hpp`:

1. Polarity along the array. With stride 1 when `n <= 1024` (otherwise `n / 512`), each step is `+1`, `-1`, or `0` as the next sample is greater, less, or equal. The stream is capped at 512 samples.
2. **classical** is the mean of the absolute polarity.
3. **σ_Δ** walks that polarity stream for crossings of `value > 0`, keeps the even-indexed crossings, and subtracts the mean polarity on the odd positions of that sublist from the mean on the even positions. Fewer than four crossings, or fewer than two even-indexed crossings, yields 0.
4. **confirmed** when `classical > 0.04` and `|σ_Δ| >= 0.005`.
5. If not confirmed, talent is `None`. Otherwise `|σ_Δ| > 0.1` selects T2, else `classical > 0.2` selects T3, else T1.

Thresholds `0.04 / 0.005 / 0.1 / 0.2` are the upstream constants.

Two facts about that definition matter for real channels.

- A strictly varying series has no consecutive ties, so the polarity stream is in `{+1, -1}`. For that stream the even-indexed crossing values are constant, **σ_Δ is identically 0**, and classical is 1. The decision is "not confirmed" on every such series. Ties are what make σ_Δ nonzero. The upstream vectors are integers and have ties.
- Multiplying a series by `λ > 0` does not change any comparison, so the whole `Evidence` value is unchanged. Negating the series negates each polarity sample, so classical is unchanged, but it does not in general negate σ_Δ. An event is a change of `polarity > 0`, and a tie fails that test on both sides. The resolved statement is [sigma_delta sign-flip correction (December 3, 2026)](docs/corrections/2026-12-03-sigma-delta-sign-flip.md).

Real residual coordinates almost never tie. The channel API therefore has two calls. `measure_channel` with the default step runs the primitive on the real series and, on this decoder, returns the degenerate evidence above. Passing a positive `quantize_step` first maps each series by `round(x / step)` and then calls the same primitive. That grid is only an adapter so the integer primitive can see real series. The legacy path does not quantize. The invariance sweep freezes the step from the baseline of each channel (`max |x| / 3.5`, nudged if a sample sits on a bin edge) and reuses it for every gauge element, so a scaling can cross bins.

## Corrections

- [sigma_delta sign-flip correction (December 3, 2026)](docs/corrections/2026-12-03-sigma-delta-sign-flip.md). Resolved. Negation is not a sign flip of σ_Δ, because events are changes of `polarity > 0` and ties stay on the non-above side. The port keeps the legacy function.
- [Geometric audit](docs/geometric-audit.md). Which measurements are constant on the gauge orbit, and which are artifacts of the frame.

## Channels

A trace from the toy decoder stores, per layer:

| Channel | Shape | Raw series | Frame-free series |
|---|---|---|---|
| Residual stream | layers × tokens × d_model | one series per coordinate, along tokens | token norms `‖x_t‖`, and consecutive inner products `<x_t, x_{t+1}>` |
| Head output | layers × heads × tokens × d_v | one series per value coordinate of each head | `‖O_h v_t‖`, the norm of that head's write into the stream |
| Neuron | layers × tokens × d_ff | the SwiGLU hidden `h_j = silu(g_jᵀu) (ℓ_jᵀu)` along tokens | `‖h_t c_j‖ = \|h_t‖ ‖c_j‖` |

Head output is the value-space vector before `O_h`, which is where `B ∈ GL(d_v)` acts. The value space has no inner product fixed by that action, so the frame-free head series is the residual write, which `B` cancels (`O B^{-1}` against `B P`). The neuron frame-free series is the same idea for `λ`: `ℓ` scales by `λ` and `c` by `1/λ`, and the write `h c` does not change.

## Gauge

The toy model is the effective decoder of §3.1: pre-norm RMSNorm without a separate gain, rotary positions, grouped-query attention, a causal mask, SwiGLU neurons, an untied unembedding, and logits rather than probabilities. Scores are `exp(u_aᵀ Q R_{c-a} Kᵀ u_c)` with no extra `1/√d_k` (that factor is not part of the effective model). The weighted sum is computed with a log-sum-exp shift, which is the same average.

The group, per §3.4:

| Factor | Action | What it fixes |
|---|---|---|
| (g4) `R ∈ SO(d)` | rotates the stream and every map that reads or writes it | norms and inner products of the stream; logits |
| (g1) `A ∈ (Cˣ)^{d_k/2}` | per key-value group, a complex scale on each rotary plane of `Q` and `K` | attention scores, hence every activation in the sweep |
| (g1) `B ∈ GL(d_v)` | per key-value group, `P ← B P`, `O ← O B^{-1}` | the head's residual write; not the value-space coordinates |
| (g2) `λ > 0` | per neuron, `ℓ ← λ ℓ`, `c ← c/λ`. The gate is not scaled | the neuron's residual write; not the hidden scalar |
| (g3) head π | swaps heads inside a key-value group | the multiset of head readings |
| (g3) neuron π | cycles neurons inside a block | the multiset of neuron readings |

The factor named \(R\) in the main sweep is drawn in `SO(d)`. The paper's (g4) is the full `O(d)`. `tests/test_orthogonal_frame.cpp` also draws det `-1` elements. \(\det(-I)=+1\) at the even widths used here, so `-I` is not that reflection. A reflection preserves norms, inner products, write norms, and logits at float64 rounding. The main sweep uses positive `λ`. The paper allows every nonzero real. `ℓ` is the linear branch and the gate is the SiLU argument. `silu(z) - silu(-z) = z`, so a negative scale on the gate is not a symmetry. Scaling `(ℓ, c)` by `λ` and `1/λ`, gate fixed, preserves the write for every nonzero `λ`, including mixed signs. `tests/test_negative_scales.cpp` surveys that on the toy model. The SmolLM2 block `negative_scales` is the same survey. The sweep still does not apply (g5) or (g6): it reads logits at `ε = 1e-5 > 0`. `tests/test_g5_g6.cpp` applies those two maps on a toy model whose tying and `ε` are set in the test.

Swapping two heads across groups without their `K` and `P` is not in the group. The test checks that this moves the logits, and that a real key-value group swap (which moves `K`, `P`, and the heads together) does not.

## Build and tests

C++17. The only dependency is the standard library.

```bash
make test
```

That builds and runs the upstream suite and every suite under `tests/`. Each prints `ALL GREEN`.

`test_legacy_repro` runs `dual_residual::evidence` on the upstream generators (`sorted`, `reverse`, `equal_heavy`, `noisy_ramp_confirmed`, `biased_walk_t2`, `moderate_local_disorder`, `all_ties`) and checks the goldens in `legacy/verify/expected_results.json`. The production and relational facades match the core on those vectors. The same arrays, placed in one residual coordinate, match again when read back through `drs::measure_channel`.

Measured on this machine (`g++ -O2`):

| vector | confirmed | talent | classical | σ_Δ |
|---|---|---|---|---|
| noisy ramp, n=1024, seed 42 | yes | T3 | 0.962890625 | -0.0922152996 |
| biased walk, n=1024, seed 8 | yes | T2 | 0.783203125 | 0.189655155 |
| moderate local disorder, n=1024, seed 0xB0B0 | no | None | 1 | 0 |

## Invariance results

Seed `20261203`. Depth 2, 64 tokens, `d_model = 8`, 4 heads in 2 key-value groups, `d_k = d_v = 4`, 8 neurons, vocabulary 12, `ε = 1e-5`, RoPE base `10000`. Weights `N(0, 0.18)`, soft tokens `N(0, 0.6)`.

Transformation laws (max absolute error). Asserted `< 1e-6`.

| law | R | A | B | lambda | head_π | neuron_π | all |
|---|---:|---:|---:|---:|---:|---:|---:|
| logits | 7.77e-16 | 5.55e-16 | 6.66e-16 | 4.44e-16 | 6.66e-16 | 5.55e-16 | 9.44e-16 |
| stream vs `R · stream` | 7.77e-16 | 3.33e-16 | 4.44e-16 | 2.22e-16 | 2.22e-16 | 3.33e-16 | 6.66e-16 |
| head value vs `B` and head_π | 4.72e-16 | 2.22e-16 | 8.88e-16 | 2.22e-16 | 2.22e-16 | 2.22e-16 | 9.99e-16 |
| neuron hidden vs `λ` and neuron_π | 4.44e-16 | 2.22e-16 | 2.78e-16 | 3.33e-16 | 2.78e-16 | 3.33e-16 | 1.44e-15 |
| head contrib norm vs head_π | 3.05e-16 | 1.67e-16 | 2.22e-16 | 1.11e-16 | 1.11e-16 | 2.78e-16 | 2.78e-16 |
| neuron contrib norm vs neuron_π | 2.50e-16 | 1.11e-16 | 1.39e-16 | 1.11e-16 | 1.11e-16 | 1.11e-16 | 2.50e-16 |

Indexed activation deviation (max abs). This is the gauge acting on the recorded tensors.

| channel | R | A | B | lambda | head_π | neuron_π | all |
|---|---:|---:|---:|---:|---:|---:|---:|
| residual raw | 2.246 | 3.33e-16 | 4.44e-16 | 2.22e-16 | 2.22e-16 | 3.33e-16 | 2.246 |
| residual norm | 8.88e-16 | 2.22e-16 | 4.44e-16 | 4.44e-16 | 2.22e-16 | 4.44e-16 | 8.88e-16 |
| residual `<x_t, x_{t+1}>` | 1.33e-15 | 4.44e-16 | 8.88e-16 | 5.55e-16 | 8.88e-16 | 4.44e-16 | 1.33e-15 |
| head value raw | 4.72e-16 | 2.22e-16 | 1.187 | 2.22e-16 | 0.700 | 2.22e-16 | 1.518 |
| head contrib norm | 3.05e-16 | 1.67e-16 | 2.22e-16 | 1.11e-16 | 0.471 | 2.78e-16 | 0.471 |
| neuron hidden | 4.44e-16 | 2.22e-16 | 2.78e-16 | 0.556 | 2.78e-16 | 0.743 | 1.149 |
| neuron contrib norm | 2.50e-16 | 1.11e-16 | 1.39e-16 | 1.11e-16 | 1.11e-16 | 0.347 | 0.347 |

On the exact real series, every channel and every factor gives classical `1`, σ_Δ `0`, confirmed false. That invariance is the tie-free degeneracy, not a property of the gauge.

Quantized evidence uses `round(x / step)` with steps frozen from the baseline: residual raw `0.7765`, residual norm `0.7673`, consecutive inner product `0.7573`, head value `0.3971`, head contrib norm `0.2905`, neuron hidden `0.3332`, neuron contrib norm `0.1565`. Cells are max `|Δ classical| / |Δ σ_Δ| / confirmed mismatches / talent mismatches`.

Indexed:

| channel | R | A | B | lambda | head_π | neuron_π | all |
|---|---|---|---|---|---|---|---|
| residual raw | 0.397 / 0.611 / 5 / 6 | 0 | 0 | 0 | 0 | 0 | 0.397 / 0.611 / 5 / 6 |
| residual norm | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| residual `<x_t, x_{t+1}>` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| head value raw | 0 | 0 | 0.524 / 0.381 / 7 / 7 | 0 | 0.302 / 0.500 / 8 / 8 | 0 | 0.556 / 0.456 / 5 / 7 |
| head contrib norm | 0 | 0 | 0 | 0 | 0.444 / 0 / 0 / 0 | 0 | 0.444 / 0 / 0 / 0 |
| neuron hidden | 0 | 0 | 0 | 0.460 / 0.500 / 3 / 3 | 0 | 0.460 / 0.500 / 2 / 2 | 0.508 / 0.500 / 3 / 3 |
| neuron contrib norm | 0 | 0 | 0 | 0 | 0 | 0.397 / 0.400 / 4 / 4 | 0.397 / 0.400 / 4 / 4 |

Multiset (series sorted by their evidence; a pure relabeling lands on 0):

| channel | R | A | B | lambda | head_π | neuron_π | all |
|---|---|---|---|---|---|---|---|
| residual raw | 0.206 / 0.595 / 5 / 6 | 0 | 0 | 0 | 0 | 0 | 0.206 / 0.595 / 5 / 6 |
| residual norm | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| residual `<x_t, x_{t+1}>` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| head value raw | 0 | 0 | 0.270 / 0.612 / 5 / 6 | 0 | 0 | 0 | 0.270 / 0.612 / 5 / 6 |
| head contrib norm | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| neuron hidden | 0 | 0 | 0 | 0.127 / 0.500 / 3 / 3 | 0 | 0 | 0.127 / 0.500 / 3 / 3 |
| neuron contrib norm | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Verdict for the quantized measurement. `inv`: the activation and the evidence match. `perm`: the indexed evidence moves and the multiset does not. `break`: the evidence multiset moves.

| channel | R | A | B | lambda | head_π | neuron_π | all |
|---|---|---|---|---|---|---|---|
| residual raw | break | inv | inv | inv | inv | inv | break |
| residual norm | inv | inv | inv | inv | inv | inv | inv |
| residual `<x_t, x_{t+1}>` | inv | inv | inv | inv | inv | inv | inv |
| head value raw | inv | inv | break | inv | perm | inv | break |
| head contrib norm | inv | inv | inv | inv | perm | inv | perm |
| neuron hidden | inv | inv | inv | break | inv | perm | break |
| neuron contrib norm | inv | inv | inv | inv | inv | perm | perm |

The test asserts the transformation laws, the indexed activation pattern in the second table (what moves, and what matches to `1e-5`), and quantized-evidence equality where the underlying series match or are only relabeled. It does not assert that a moved series must change classical or σ_Δ. On this seed, the moved series did change them, as in the verdict.

Two controls outside the table:

- Negative and mixed-sign `λ`, gate fixed, leave logits and the neuron write norm at about `1e-16` and scale each hidden by its own `λ` (`tests/test_negative_scales.cpp`). A negative scale on the gate moves logits: one gate by `0.123`, every gate by `0.856`. The single-neuron probe `λ = -1.7` is one element of that survey. Its exact evidence stays degenerate.
- A key-value group swap leaves logits alone (error about `1e-16`) and permutes head outputs. A cross-group swap of `Q` and `O` only moves logits by `1.017`.

## Checkpoint gauge

`python/checkpoint_gauge.py` runs the same channels and the same gauge on [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) (LlamaForCausalLM, Apache-2.0, 30 layers, d_model 576, 9 heads in 3 key-value groups, head dim 64, d_ff 1536). It is not part of `make test`.

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r python/requirements.txt
python3 python/checkpoint_gauge.py
python3 python/checkpoint_gauge.py --g5-g6
```

`--g5-g6` is the separate logit-shift and global-scale probe. It writes `python/results/smollm2-135m-g5-g6.json` and does not rewrite the measurement grid above. The shipped checkpoint ties the head and uses `ε > 0`, so that file is not a claim that (g5) or (g6) is a symmetry of the released weights. The reading is item 5 of the geometric audit.

The script compiles `tools/series_evidence.cpp` against `legacy/dual_residual.hpp` and sends every series through that primitive. RMSNorm gains are absorbed into the maps that read them, and a tied `lm_head` is cloned before the final gain is absorbed. The rotary torus uses the planes this checkpoint's RoPE actually rotates, coordinate `i` with `i + head_dim/2`.

Prompt length 64, seed 20261203. Numbers below are from that run (`python/results/smollm2-135m.json`).

### Ties and the exact-series degeneracy

Consecutive token pairs, unmodified checkpoint.

| dtype | channel | ties / pairs | series with a tie | exact evidence degenerate |
|---|---|---:|---:|---:|
| float32 | residual | 0 / 1,088,640 | 0 / 17,280 | 17,280 / 17,280 |
| float32 | head value | 4 / 1,088,640 | 4 / 17,280 | 17,276 / 17,280 (1 confirmed, max \|σ_Δ\| = 0.1) |
| float32 | neuron hidden | 0 / 2,903,040 | 0 / 46,080 | 46,080 / 46,080 |
| bfloat16 | residual | 1,549 / 1,088,640 | 1,447 / 17,280 | 15,833 / 17,280 (354 confirmed) |
| bfloat16 | head value | 8,830 / 1,088,640 | 3,192 / 17,280 | 14,088 / 17,280 (723 confirmed) |
| bfloat16 | neuron hidden | 2,584 / 2,903,040 | 2,481 / 46,080 | 43,599 / 46,080 (615 confirmed) |

In float32 the degeneracy is what the network actually produces: the residual and the neurons have no exact ties, and the head values have four. It is not only a toy-model artifact. bfloat16 rounding creates ties, and then σ_Δ is no longer identically 0. Hundreds of bfloat16 series confirm.

### Logits

Max absolute logit change after absorbing the gains: float32 `5.60e-5`, float64 `1.47e-13` (the tied head was cloned in both). Float64 arithmetic is the float32 checkpoint promoted to float64. When the residual is float64, RMSNorm's variance stays in float64. The library's float32 reduction is not rotation-equivariant; it produced the old rotation residual of `5.20e-5`.

| factor | float32 | float64 |
|---|---:|---:|
| R | 5.03e-4 | 1.52e-12 |
| A | 5.44e-5 | 1.10e-13 |
| B | 1.61e-3 | 3.69e-12 |
| lambda | 1.34e-4 | 2.84e-13 |
| head_π | 5.34e-5 | 9.59e-14 |
| neuron_π | 4.96e-5 | 8.04e-14 |
| all | 7.21e-3 | 1.28e-11 |
| cross-group head swap, not in G | 32.496 | 32.496 |

In-group factors stay under `1.3e-11` in float64 and under `7.3e-3` in float32. `max |RᵀR − I|` for the float64 rotation is `1.33e-15`. Applying `R = I` through the same weight updates gives logit change `0`. The out-of-group swap moves logits by 32.5 in both dtypes.

`-I` (determinant `+1` at `d = 576`), a pure Householder, and a rotation times that Householder are in `orthogonal_frame` of the results file. Float64 logit changes are `0`, `8.68e-13`, and `1.84e-12`. Write norms and token norms stay at rounding level. Exact σ_Δ of the raw coordinates stays 0, because those series have no ties.

### Float64 verdict

Quantized evidence, same grid rule as the toy sweep (`step = max|x| / 3.5` per channel). A series counts as moved only when its max absolute change exceeds `1e-5` of the channel's magnitude; smaller residuals are the depth-30 matmul dust. `inv`: not moved. `perm`: moved, and the evidence multiset matches. `scale-blind`: moved, and the indexed evidence matches. `break`: the evidence multiset moves.

| channel | R | A | B | lambda | head_π | neuron_π | all |
|---|---|---|---|---|---|---|---|
| residual raw | break | inv | inv | inv | inv | inv | break |
| residual norm | inv | inv | inv | inv | inv | inv | inv |
| residual `<x_t, x_{t+1}>` | inv | inv | inv | inv | inv | inv | inv |
| head value raw | inv | inv | break | inv | perm | inv | break |
| head contrib norm | inv | inv | inv | inv | break | inv | break |
| neuron hidden | inv | inv | inv | break | inv | perm | break |
| neuron contrib norm | inv | inv | inv | inv | inv | perm | perm |

Head contribution norms under `head_π` and under `all` move by `70.3`, the size of the permutation, and the logits move by about `1e-13`. The quantized evidence multiset differs by one classical bin (`0.0159`). That is the grid, not a failed permutation.

## Assumptions

- The decoder is a random effective model of the paper's shape, not a trained checkpoint. The gauge identities are algebraic; the numbers above are the floating-point residual of one forward pass.
- RMSNorm has no gain vector. Section 3.3 absorbs a gain into the maps that read it.
- Head permutations in the sweep stay inside a key-value group. Permuting whole key-value groups is the same finite factor and is checked on its own.
- The absolute grid is a property of the measurement, not of the gauge. Another step changes the evidence numbers. It does not change the tensor laws.
- Upstream history was not imported. The copied primitive is the commit named above.
