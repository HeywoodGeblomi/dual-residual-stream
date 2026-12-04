# Evidence statistics, invariant by construction

Open item 6 of [the geometric audit](geometric-audit.md). The audit gives no acceptance condition. The condition used here is stated at the end. This note does not retest the quantization grid. Item 4 is resolved separately. The toy sweep and the SmolLM2 run are not treated as a proof of this item.

## The question

Whether any evidence statistic, as opposed to the norm and Gram data it is fed, is invariant on \(\mathcal{G}\) by construction. The checked invariances of quantized classical and σ_Δ on norm and inner-product channels are empirical on these two runs. The construction that is actually proved by the comparison rules is narrower: classical of one series under monotone reparametrization of that series, and σ_Δ identically 0 when that series has no ties.

## Composition

`dual_residual::evidence` reads one ordered series and returns four fields: classical, σ_Δ, confirmed, and talent (`legacy/dual_residual.hpp`). Write \(\mathrm{Ev}(s)\) for that record.

If two series are equal as sequences of real numbers, every function of the series takes the same value, so \(\mathrm{Ev}(s)=\mathrm{Ev}(s')\). The statistic adds no invariance the series did not already have, and it removes none. Confirmed and talent are functions of the two floats classical and σ_Δ and of the locked thresholds `0.04`, `0.005`, `0.1`, and `0.2`. They introduce no further symmetry.

The same sentence applies after quantization, once the quantized series are equal. It applies for any stride. In this repository the stride is 1 when \(n\le 1024\) and \(n/512\) otherwise; every series below is in the stride-1 regime. An identical series has identical strided samples either way.

Token order is the order of the series. \(\mathcal{G}\) does not reorder time. The primitive is not invariant under a permutation of the samples inside one series.

## Which series are exactly invariant

The identities below are the definitions in `include/drs/decoder.hpp` and `include/drs/gauge.hpp`, over \(\mathbb{R}\), before rounding. They are the usual bilinear cancellations, not a new property of classical or σ_Δ.

**Stream frame.** For \(R\in O(d)\), \(R^{\top}R=I\), so \(\|Rx\|=\|x\|\) and \(\langle Rx,Ry\rangle=\langle x,y\rangle\). The token-norm series and the consecutive-inner-product series are therefore fixed, with labels fixed. There is one norm series per layer and one consecutive-inner-product series per layer; a rotation has no slot left to relabel. The full Gram matrix is invariant as well. The primitive never sees it. Only the ordered series that is actually passed in has to be invariant, and that is all the composition uses.

**Head write.** For invertible \(B\), the gauge sends \(O\mapsto OB^{-1}\) and the value vector \(v\mapsto Bv\), so \(OB^{-1}Bv=Ov\). The residual write and its Euclidean norm are fixed for that head label. A head permutation \(\pi\) inside a key-value group moves the series of head \(h\) to the series of head \(\pi(h)\). Equality is required after that relabeling: the gauged series in slot \(\pi(h)\) equals the baseline series in slot \(h\). The tuple in fixed slot order is not invariant, and the multiset of series is. Value-space coordinates are not on this list. They are moved by \(B\).

**Neuron write.** For \(\lambda\neq 0\), with the gate fixed, \(\ell\mapsto\lambda\ell\) and \(c\mapsto c/\lambda\). The hidden scalar is \(h=\mathrm{silu}(g^{\top}u)\,(\ell^{\top}u)\). When \(u\) is unchanged, \(h\mapsto\lambda h\), so \(hc\) and \(|h|\,\|c\|\) are unchanged. A neuron permutation is the same relabeling rule as a head permutation. The hidden series itself scales by \(\lambda\). It is not an invariant channel.

**Rotary scale.** A positive multiple of the identity on the key space commutes with every RoPE block and cancels between \(Q\) and \(K\). The scores, and therefore every activation this decoder records, are unchanged. The test uses \(A=2I\) with RoPE angles held at 0, so the cancellation is the one just stated. A matrix that does not commute with the rotary block is not given this identity.

**What is not invariant.** A raw residual coordinate is a basis functional of the curve. A generic \(R\) mixes coordinates. An unsigned permutation matrix is a special orthogonal element: it permutes those coordinate series, and after the inverse relabeling the series match. A sign, including \(-I\), negates coordinate series. Negation is not equality. Norms and inner products do not see that sign.

## Comparison rules, which do not mention \(\mathcal{G}\)

These are the facts the polarity code actually proves. They apply to one series, invariant or not.

- If \(\phi:\mathbb{R}\to\mathbb{R}\) is strictly increasing, every consecutive comparison is unchanged, so the polarity stream is unchanged and the whole `Evidence` record is unchanged. Positive scaling, \(\phi(x)=\lambda x\) with \(\lambda>0\), is this case. It does not require the series to be a gauge-invariant channel. The neuron hidden series under \(\lambda=2\) is the gauge-shaped example: the series changes, the record does not, and the reason is the comparisons, not composition on an unchanged series.
- If \(\phi\) is strictly decreasing, every polarity sample negates, so classical, the mean of the absolute polarity, is unchanged. σ_Δ reads the crossing pattern of `polarity > 0`, not the absolute polarity. It need not be unchanged, and confirmed and talent can fall with it. Negating one series is not an element of \(\mathcal{G}\).
- If \(n\le 1024\) and the series has no consecutive ties, the polarity stream lies in \(\{+1,-1\}\), classical is 1, the even-indexed crossing values are constant, and σ_Δ is 0. Confirmed is false and talent is `None`. Any two tie-free series agree, whether or not one is a gauge image of the other. That agreement is the degeneracy in audit §4. It is not an orbit constant of the channel.

## Quantization

Let \(q_{\mathrm{step}}(s)_t=\mathrm{round}(s_t/\mathrm{step})\) for a fixed \(\mathrm{step}>0\). If \(s=s'\) and the step is the same number, then \(q(s)=q(s')\) and \(\mathrm{Ev}(q(s))=\mathrm{Ev}(q(s'))\) by the composition above.

The test uses the sweep's expression \(\mathrm{step}=\max|s|/3.5\) computed from the invariant series. Equal series give equal maxima, hence equal steps. The bin-edge nudge in the sweep is not used here, and this suite does not vary the grid.

Item 4 is resolved. The step is constant on a gauge element exactly when that element preserves \(\max|x|\). On the toy model, token norms, consecutive inner products, and both write norms keep the refit step to about `1e-15`. That fact does not promote the quantized statistic to an identity in floating point. `round` jumps at a half-integer. On SmolLM2 the largest head write sits on that edge (`109.00412860291881`, exactly `3.5` steps). After the gauge it is `1.42e-11` smaller, the bin flips from 4 to 3, and quantized classical, as a multiset, differs by one polarity. σ_Δ, confirmed, and talent match on that run. Offsets that move the sample off the edge give no flip. So a quantized statistic of an approximately invariant channel is still not invariant by construction.

## What does not follow in floating point

The real identities are not bitwise identities of IEEE evaluation.

- A matrix with \(R^{\top}R=I\) only up to rounding does not preserve norms or inner products. Summation is not associative, and `sqrt`, `exp`, and `silu` are correctly rounded. `tests/test_construction_invariance.cpp` applies one Householder, built in float, to integer vectors and records that some norms differ as bit patterns. The construction's hypothesis, that the series is unchanged, is false for that matrix.
- \(\mathrm{Ev}\) is discontinuous. It depends on the signs of consecutive differences. On the integer series \(3,7,7,8,1,2\), classical is \(0.8\), σ_Δ is \(1\), confirmed is true, and the talent is T2. Replacing the second \(7\) by the next representable value toward \(8\) makes classical \(1\), σ_Δ \(0\), confirmed false, and the talent `None`. One ulp is enough. A bound on \(\|s-s'\|_\infty\) does not imply a bound on the evidence fields.
- Therefore the toy table and the SmolLM2 verdict, where norm and inner-product channels match to about `1e-15` (toy) or to `3.64e-11` and `9.31e-9` (SmolLM2, float64), remain empirical. Those tolerances are not this argument. When the real series are not bitwise identical, equality of the quantized statistic is not the composition above. Item 4's boundary sample is the concrete case: the head-write channel is invariant at `5.70e-11`, and quantized classical still moves by one polarity.

The exact fragment that floating point does represent is what the test checks. Monomial matrices with entries in \(\{-1,0,1\}\), the scales \(2\) and \(1/2\), and integer or dyadic channels make the products, the sums of those products, and the square roots of equal perfect integer sums bitwise identical. On that fragment the real identities and the composition are equalities of bit patterns, not tolerances.

## What the test checks

`tests/test_construction_invariance.cpp` runs the toy decoder (`apply_gauge`, `forward`, `measure_channel`) on three exact fixtures. RoPE angles are held at 0 and \(\varepsilon=2>0\), so the arithmetic below does not use the \(\varepsilon=0\) symmetry of item 5. The block weights of the first two fixtures are zero, and the residual equals the integer embedding.

1. **Norm series, nontrivial statistic.** Embeddings \((3,0),(7,0),(7,0),(8,0),(1,0),(2,0)\). The token-norm series is that list. Its evidence is classical \(0.8\), σ_Δ \(1\), confirmed, talent T2, so the match is not the tie-free degeneracy. Under \(-I\) (\(\det=+1\) at \(d=2\)) and under the coordinate transposition (\(\det=-1\)) the norm series and its four evidence fields are bitwise equal. The transposition relabels raw coordinates: indexed raw evidence changes, and the inverse relabeling restores the raw series and their evidence. \(-I\) negates the raw witness. Classical of that negated series matches; σ_Δ goes from \(1\) to \(0\), and confirmed falls. The norm series does not see the sign.
2. **Inner-product series, same witness.** Six-dimensional integer tokens whose consecutive dots are \(3,7,7,8,1,2\). The same two orthogonal elements leave that series and its evidence bitwise equal. The consecutive-inner-product channel, not only the norm channel, carries a nontrivial statistic.
3. **Labels, \(\lambda\), \(B\), and \(A\), on a live block.** Integer weights, \(Q=K=I\), \(\lambda=2\) on one neuron, \(B=2I\), \(B\) the value-coordinate swap, \(A=2I\), an in-group head swap, and a neuron swap. Head-write and neuron-write norms, token norms, and consecutive inner products match bitwise, and so do their evidence fields. Head and neuron swaps do not match in slot order; they match after the inverse relabeling. \(\lambda=2\) and \(B=2I\) scale the hidden series and the value series by exactly \(2\). Those series change. Their evidence does not, which is the strictly-increasing comparison rule. The write-norm series do not change, which is composition. \(A=2I\) leaves every recorded series bitwise equal on a run whose attention is not identically zero.

Separate from the group action, on the same integer witness: multiplication by \(2\) and by \(1/2\) leaves the whole record bitwise equal and changes the values; multiplication by \(-2\) leaves classical and changes σ_Δ. Two different tie-free series both have classical \(1\), σ_Δ \(0\), confirmed false. Quantization with \(\mathrm{step}=\max|s|/3.5\) taken from the invariant series reproduces the quantized values and the quantized record on the gauged copy. The test does not vary the grid.

The float section does not use a tolerance. The Householder built by `householder_reflection` changes the bit pattern of some integer-vector norms. The one-ulp edit above changes every evidence field. Neither is reported as invariance.

## Acceptance condition

The audit states none. The condition used for this item is:

- The exact-arithmetic claim is accepted when the composition, the channel identities, the label rule, the comparison-rule facts, the quantization assumption, and the floating-point gap are stated as above, and when `tests/test_construction_invariance.cpp` checks the exact fragment with bitwise equality rather than with the sweep's tolerances.
- Floating-point invariance of the statistics on the two measured runs is not part of that acceptance. It is not claimed.

## What is still open

Item 6 is not fully closed. The missing evidence is specific.

- No proof, and no bitwise check, that classical, σ_Δ, confirmed, or talent stay put under a gauge element once the series they read differ by rounding. The Householder counterexample shows the series need not be bitwise identical, and the one-ulp tie shows that this is enough to change every field. The published toy and SmolLM2 matches of the unquantized norm and inner-product channels stay empirical.
- Item 4 is no longer open. It names the grid and shows that preserving \(\max|x|\) preserves the step. It also shows the remaining gap for the quantized statistic: the SmolLM2 head write of layer 29, head 1, token 59 lies on a bin edge, and a gap of `1.42e-11` changes quantized classical by one polarity. That is floating-point discontinuity, not a missing description of the grid.
