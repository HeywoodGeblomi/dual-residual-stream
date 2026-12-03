# sigma_delta sign-flip correction (December 3, 2026)

**Status: resolved.** The gauge reading is in the [geometric audit](../geometric-audit.md) and summarized at the end of this note. Decision (b): the legacy behavior is the definition. The port does not change it. The claim "negating the array flips the sign of σ_Δ" was a description error, not a bug in the primitive.

## The claim

An earlier description of the port said that negating the input array flips the sign of σ_Δ, while classical stays put, so `|σ_Δ|`, `confirmed`, and the talent are unchanged.

Upstream does not say that. The locked text calls σ_Δ "even-indexed event parity" (`legacy/dual_residual.hpp` header, `legacy/dual_residual_relational.hpp`). The decision table is symmetric in the sign of a sigma *number* (`std::fabs` in `dual_confirm` and `compute_talent`, pinned by `legacy/tests/test_table_lock.cpp`). That is a different statement from symmetry under negation of the input.

## Reproduced numbers

`biased_walk_t2(1024, 8)` from `legacy/tests/generators.hpp`, cast to double and multiplied by `-2.5`, through `dual_residual::evidence` (`g++ -O2`). The integer series and the double series agree before the scale. `tests/test_sigma_negation.cpp` pins this.

| | original | times `-2.5` |
|---|---:|---:|
| classical | 0.7832 (`0.783203125`) | 0.7832 (`0.783203125`) |
| sigma_delta | 0.1897 (`0.189655155`) | 0 |
| confirmed | 1 | 0 |
| talent | T2 | None |
| polarity samples that fail to negate | 0 of 512 | |
| polarity zeros | 111 | 111 |
| crossings of `value > 0` | 232 | 150 |
| `Sigma::n_events` | 116 | 75 |
| even_mean | -0.37931034 | 1 |
| odd_mean | -0.568965495 | 1 |

`n_events` is half the crossing count here because both crossing counts are even: the code keeps crossings 0, 2, 4, … and stores that length. 116 = 232/2 and 75 = 150/2.

Order comparisons on the scaled series are the exact reversals of the integer comparisons (0 mismatches). The values fit in double exactly, and `-2.5` is dyadic, so this is not a float/int conversion, a clamp, or a rounding of the scale.

## Root cause

Polarity and the event test are different comparisons.

Polarity (`legacy/dual_residual.hpp`, `detail::polarity_stream_strided`, the three-way branch at the comparison of `a[i + stride]` with `a[i]`) emits `+1`, `-1`, or `0`. Negating the array negates every one of those samples. classical is the mean of their absolute values, so it is unchanged. No threshold other than equality is involved.

An event is not a sign change of that sample. `detail::compute` (same file) sets

```cpp
bool above = stream[0] > c;
bool now = stream[t] > c;
```

with `c = 0` passed from `evidence`. A crossing is an index where this bit changes. `Sigma::n_events` is then the number of even positions in that crossing list. even_mean and odd_mean are the mean polarity *values* on the even and odd positions of that even-indexed sublist, and σ_Δ is even_mean − odd_mean.

`sample > 0` is true only for polarity `+1`. Polarity `0` and `-1` are the same side. After negation, `+1` and `-1` swap sides, and `0` stays on the non-above side. The above-bit is therefore not the complement of the above-bit of the negated stream, the crossing list changes, and the even/odd means are not the negations of the original means.

On this walk the first polarity tie has above-bit 0 on both sides, while the first nonzero polarity sample flips its above-bit. That is the whole mechanism. There is no separate sign convention, clamp, or float path inside `compute`.

## What σ_Δ computes, and how negation acts

Let `p_t ∈ {+1, 0, -1}` be the polarity stream, and let `b_t = 1{p_t > 0}`.

- Crossings are indices `t ≥ 1` with `b_t ≠ b_{t-1}`. Fewer than 4 crossings yields σ_Δ = 0.
- `f_j` is crossing number `2j`. Fewer than 2 of those yields σ_Δ = 0. `n_events` is the number of `f_j`.
- even_mean is the mean of `p_{f_j}` over even `j`, odd_mean over odd `j`.
- σ_Δ = even_mean − odd_mean.
- classical = mean `|p_t|`.
- confirmed and talent read `|σ_Δ|` and classical. They do not see the sign of σ_Δ except through that absolute value.

Under a negation that preserves ties (true for this integer series times `-2.5`):

- `p` becomes `-p`, so classical is unchanged.
- `b_t` becomes `1{p_t < 0}`, which equals `1 - b_t` only at samples where `p_t ≠ 0`.
- If every `p_t` is nonzero, the crossing indices stay put, the values at those indices negate, and σ_Δ negates. A strict `±1` stream also forces the even-indexed landing values to be constant, so that common value makes even_mean = odd_mean and σ_Δ = 0. The sign identity holds as `0 = -0`. `tests/test_zero_necessity.cpp` already requires σ_Δ = 0 when the input has no ties.
- If any `p_t` is 0, the crossing set can change and σ_Δ need not negate. The walk above is the witness: `0.189655155` goes to `0`, not to `-0.189655155`, and confirmed goes from 1 to 0.

## Decision

The behavior matches the locked definition. Changing `>` to a symmetric test would change the crossing set on this golden vector and would retune a frozen oracle. `legacy/` stays verbatim. The port still calls `dual_residual::evidence` with no second implementation and no flag.

`tests/test_sigma_negation.cpp` pins the table, the 232 → 150 crossing counts, the tie's above-bit, and the strict-stream case. `tests/test_invariance.cpp` still pins the same witness inside the gauge run.

## Gauge reading (from the geometric audit)

The [geometric audit](../geometric-audit.md) (merged in PR #4, commit `6c75062`) puts this result in the frame of arXiv 2612.02679. Its §2 and §4 settle what the observed numbers mean.

- **Not odd under negation.** On `biased_walk_t2(1024, 8)` times `-2.5`, σ_Δ goes from 0.1897 to 0, and `n_events` goes from 116 to 75. The 111 flat steps (polarity 0) stay on the "not above" side of `stream[t] > 0`, so the crossing set is not mirrored. This is the locked definition, not a bug.
- **Negating one series is not a gauge element.** The gauge group acts on the whole residual stream as \(x_t \mapsto Rx_t\), with \(R \in O(d)\), and changes every weight that reads or writes the stream to match. Negating one scalar series is a strictly decreasing reparametrization of a single readout, so it is not in the group. The nearest group element is \(R=-I\), which negates every coordinate at once. It is in \(SO(d)\) for the even widths used here (8 and 576). It leaves norms and inner products unchanged and negates each raw coordinate series. So σ_Δ of a raw coordinate is gauge-dependent, as raw coordinates already are.
- **When σ_Δ is gauge-invariant.** σ_Δ is a statistic of one scalar series. It is gauge-invariant only when that series is: token norms, consecutive inner products, or the norms of head and neuron writes, up to relabeling. In exact arithmetic this follows by construction. In floating point, small differences near ties or quantization bin edges can still move it, and the audit lists the grid as an open question.

A write-up should say "σ_Δ is not odd under negation" and cite the table above, not describe a sign flip.
