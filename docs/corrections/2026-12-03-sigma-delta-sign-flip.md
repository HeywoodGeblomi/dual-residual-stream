# sigma_delta sign-flip correction (December 3, 2026)

**Status: open.** Do not treat the claim "negating the array flips the sign of σ_Δ" as established. Resolve this note before any write-up does.

## The claim

An earlier description of the primitive said that negating the input array flips the sign of σ_Δ, while classical (the mean absolute polarity) stays put, so `|σ_Δ|`, `confirmed`, and the talent are unchanged.

## What was measured

The legacy generator `biased_walk_t2(1024, 8)` was cast to double and multiplied by `-2.5`. The same `dual_residual::evidence` path was run on the original series and on the negated series (`g++ -O2`).

| | original | times `-2.5` |
|---|---:|---:|
| classical | 0.7832 (`0.783203125`) | 0.7832 (`0.783203125`) |
| sigma_delta | 0.1897 (`0.189655155`) | 0 |
| confirmed | 1 | 0 |
| talent | T2 | None |

σ_Δ did **not** become `-0.1897`.

The per-step polarity samples did flip exactly. Of the 512 polarity values the primitive keeps (the cap in `polarity_stream_strided`), every sample of the negated series is the negation of the original sample, zeros included. Mismatches: 0.

The event statistics that σ_Δ is built from did not flip. `Sigma::n_events` is the count of even-indexed crossings whose polarity values are split into the even and odd means. That count and those means changed:

| | original | times `-2.5` |
|---|---:|---:|
| n_events | 116 | 75 |
| even_mean | -0.37931034 | 1 |
| odd_mean | -0.568965495 | 1 |
| even_mean − odd_mean | 0.189655155 | 0 |

So the sign of σ_Δ failed to flip because the event count and the even/odd means change under negation, even though the per-step polarities flip exactly.

## What this does not settle

This is one vector, one scale (`-2.5`), and the current code. It refutes the general claim on that input. It does not supply a replacement rule for what negation does to σ_Δ, and a tie-free series whose σ_Δ is already 0 does not test the claim either.

`tests/test_invariance.cpp` pins the numbers in the tables above and asserts that this vector's σ_Δ is not the negation of the baseline. It does not assert a sign-flip law.
