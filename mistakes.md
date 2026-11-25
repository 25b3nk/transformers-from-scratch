# Mistakes log

Format: date · item · what I said → *why my rule was wrong*. Newest first.

## M2: multi-head attention

- 2026-11-25 · M2 Step 2 test design · Said `no_grad` is needed for the weight copy "to skip unneeded autograd computation" (1 hint) → *I gave a side benefit, not the reason it is required.* `copy_` is in-place on a leaf `nn.Parameter` with `requires_grad=True`, which torch refuses; `no_grad` stops autograd recording it.
- 2026-11-25 · M2 Step 2 test design · For float64, answered with tensor `.to(torch.float64)` and didn't say what a float64 `x` into a float32 module does (2 hints) → *I thought about the input tensors, not the reference module's parameters.* `nn.MultiheadAttention` builds float32 params; `copy_` keeps the destination dtype (silent downcast), then the forward matmul float64 × float32 raises. Fix: `dtype=torch.float64` at construction (or `module.to(...)`).
- 2026-11-25 · M2 Step 2 test design · Gave `b_out` as (C, C) → *a slip: I copied the weight's shape.* A bias has one entry per output feature: (C,).
- 2026-11-25 · M2 Step 2 test design · First signature `mha(x, W, b)` → *I left out H and the output projection.* H can't be inferred from W's shape, and W_out / b_out are separate parameters. Final: `mha(x, W_in, b_in, W_out, b_out, n_heads)`, all in torch layout (`x @ W.T`).
- 2026-11-23 · M2 Step 1 #9 · Said `forward` returns the attention output (B, T, C) → *I forgot the tuple, and forgot the batch_first=False default I had just stated.* It always returns `(attn_output, attn_weights)` (the weights are `None` if `need_weights=False`), and the output is (T, B, C) unless `batch_first=True`.
- 2026-11-23 · M2 Step 1 #8 · Said the parameter count depends on H "because d is set and we add heads, C = H·d" → *I held d fixed, which really grows C.* The count is 4C² + 4C (624 at C = 12), with no H in it. For a fixed C, H only regroups the columns (d = C/H).
- 2026-11-23 · M2 Step 1 #7a · Scores einsum tried as `BHTd,BHdT->BHTT` (with `k.transpose`), `Bijk,Bikj->Bijj`, then `bhtd,bhtd->bhtt` (the exact 10-20 string; 1 hint) before `bhid,bhjd->bhij` → *I still give einsum letters by size, not by axis.* Query position i and key position j are different axes, so they need different letters, even though both have size T. The summed d appears in both inputs and not in the output. No transpose needed. **Third time this has come up (10-20, 11-23 ×2).**
- 2026-11-23 · M2 Step 1 #6 · Gave head 1's columns as 0,1,2,3 → *I gave head 0's block; my own formula h·d…(h+1)·d with h = 1 gives 4..7.* Plug the index into the formula instead of recalling.
- 2026-11-23 · M2 Step 1 #6 · For `reshape(B,T,d,H)`, first said column j → head j % H (right), then dropped it for "iterate row-wise d items per head" (2 nudges) → *I described the (H, d) split again.* With H last, the 12 values fill a d × H grid row by row, so a head is a grid column: head 0 = 0,3,6,9 (interleaved), not 0..3. Test fails: same shapes, different columns per head.
- 2026-11-23 · M2 Step 1 #5 · Couldn't say what goes wrong with `x @ in_proj_weight[0:C]` without `.T` (2 hints) → *a square (C, C) slice passes the shape check, so I had no reason to doubt it.* `nn.Linear` row i = the weights for output feature i, so skipping `.T` silently applies W_qᵀ and only `allclose` catches it. Square weights hide layout bugs; write one output entry out by hand.
- 2026-11-23 · M2 Step 1 #5 · Asked for output 0 both ways, gave outputs 0 and 1 of `x @ W.T` (`a·x0 + b·x1`, `c·x0 + d·x1`) → *I answered a different question.* Output 0 of `x @ W` is `a·x0 + c·x1` (column 0).
- 2026-11-22 · M2 Step 1 #3 · Said torch `.view` works on the merge right after `transpose(0,2,1,3)` "since the data is contiguous" (needed a hint) → *a transpose moves no data, only strides, so the (B,T,H,d) result is non-contiguous and `.view` raises.* Use `.contiguous().view` or `.reshape`; NumPy `reshape` copies silently. Same point as fluency item 1 (11-09), forgotten.
- 2026-11-22 · M2 Step 1 #4 · Packed `in_proj_weight` predicted as (3, C, C), then (C, 3C) (2 hints) → *I stacked on a new axis, then used the `x @ W` layout.* It is one `nn.Linear` weight, (out, in) = (3C, C); rows 0..C−1 Q, C..2C−1 K, 2C..3C−1 V.
- 2026-11-22 · M2 Step 1 #4 · Said the projection "applies on the last two indices of x" → *`x @ W` sums over the last axis only;* B and T are both carried through.
- 2026-11-22 · M2 Step 1 #4 · Gave `out_proj.weight` as (B, T, 3C) (needed a hint) → *I gave an activation shape for a weight.* Weights have no B/T; out_proj is (out, in) = (C, C).
- 2026-11-21 · M2 Step 1 #1 · Split `x` into heads directly, no Q/K/V projection, and described `x`'s C as "the vector from multiple heads" → *I treated the input as already per-head.* `x` is token embeddings; heads exist only after `q = x @ W_q + b_q` (and k, v), each W (C, C).
- 2026-11-21 · M2 Step 1 #1 · Left out the output projection and wasn't sure it existed → *I thought MHA ended at the merge.* After merge (B,T,C) comes `@ W_o + b_o`, W_o (C, C), output still (B,T,C).
- 2026-11-21 · M2 Step 1 #1 · First merge said "merge it to B T H d" without naming the op → *(B,H,T,d) → (B,T,H,d) is a transpose, not a reshape; the reshape only comes after it.*

## M1: softmax + SDPA

- 2026-11-20 · M1 attention · Causal mask built as `triu(full(-inf), k=1) + 1` and multiplied into the scores (same as the 11-11 multiply-mask prediction) → *a mask must replace values, not scale them.* score · −inf is −inf only for score > 0; a negative score gives +inf and 0 gives NaN. Fixed with `np.where(mask, -np.inf, scores)`.
- 2026-11-20 · M1 attention test · Causal test passed with the multiply bug because q, k, v came from `rng.random` → *all-positive inputs make every score positive, so the sign bug can't show* (same pattern as the 10-22 all-ones test). Causal test briefly used `-q` (one sign only); then q, k, v switched to `rng.standard_normal` (mixed signs, all tests). Stand-in with the multiply mask fails on both (softmax `inf - inf` → NaN).
- 2026-11-20 · M1 attention · First run of `attention` had no √d_k → *predicted the scaling on paper (#2) but didn't carry it into code.* No-mask test failed with `AssertionError`. Check code against each paper prediction before running.
- 2026-11-20 · M1 attention prediction · Said `test_softmax` would fail because softmax isn't implemented → *softmax was done on 11-18.* Predicted run was 3 collected, 1 pass; actual 1 failed (no √d_k), then 2 passed / 1 failed.
- 2026-11-20 · M1 attention prediction · Gave shapes for Q·Kᵀ (right) but not the transpose expression or the meaning of a softmax row until asked; causal test outcome given as "may fail" → *a prediction has to be committed and exact (expression, error type), or it can't be checked.*

- 2026-11-18 · M1 softmax · `np.max(arr)` / `np.sum(...)` with no axis → *reduced over the whole array, so every row was normalized by the global max/sum.* `[[1000, 1001], [0, 1]]` gave row 2 = [0, 0] (underflow). Reduce over `axis=-1`.
- 2026-11-18 · M1 softmax · `np.max(arr, axis=-1)` gave shape `(2,)`, subtracted directly → *broadcasting aligns from the right, so a `(2,)` max hit columns, not rows* (output `[[0, inf], [0, 1]]`). Keep the reduced axis as size 1 (`(B,H,T,1)`, as predicted 11-11).
- 2026-11-18 · M1 softmax · Fixed the max with `[:, None]` → *only correct for 2-D;* a 3-D input still subtracted column-wise, and 4-D raised `ValueError`. `expand_dims(axis=-1)` / keepdims works for any ndim.
- 2026-11-18 · M1 softmax · Fixed the max but not the sum → *same dropped-axis bug, in the divisor.* `[[0, 1], [0, 3]]` gave row sums [1.222, 0.989].
- 2026-11-18 · M1 softmax test · Picked multi-row cases (`[[1000, 1001], [0, 1]]`) whose rows are identical after subtracting each row's max → *if every row has the same sum, dividing by row or column sums gives the same answer, so the test can't see the bug.* Use rows that differ after max-subtraction (random inputs).
- 2026-11-18 · M1 softmax test · `np.sum(softmax, axis=-1)` → *summed the function object, not its output* (`AxisError` on a 0-d object array).
- 2026-11-18 · M1 softmax test · `np.all(row_sums, 1)` to check sums == 1 → *`np.all`'s 2nd arg is `axis`, not a comparison value.* Use `np.allclose(row_sums, 1)`.
- 2026-11-18 · M1 softmax test · Commented out the value asserts and dropped the 2-row case to get green → *weakening the test to make it pass reopens the 11-17 gap* (constant output passes again).
- 2026-11-18 · process · Ran the test twice without the asked-for prediction → *skipping "paper first" removes the check on my own model.*
- 2026-11-17 · M1 softmax test · Checked `softmax([1000, 1001])` only against `softmax([0, 1])` → *two outputs of my own function agreeing proves shift invariance, not correctness (same as 11-09).* A constant `[0.5, 0.5]` would pass; added the independent `[1, e] / (1 + e)` reference.
- 2026-11-17 · M1 softmax test · Wrote `assert np.isfinite(softmax(...))` → *an array of 2+ bools has no single truth value, so `assert` raises `ValueError`, not a pass or fail.* Wrap it in `np.all(...)`.
- 2026-11-17 · M1 causal test · Called the torch kwarg `isCausal` → *I guessed the name from memory in camelCase; PyTorch kwargs are snake_case.* It's `is_causal=True`; a wrong kwarg raises `TypeError`, which would look like a test failure for the wrong reason.
- 2026-11-16 · M1 test code · Built `root_dir` as `Path(__file__).resolve().parent` → *`__file__`'s parent is the folder the test sits in (`tests/`), not the repo root.* `.parent.parent` is the root; the expected first failure (ModuleNotFoundError) would have hidden this bug.
- 2026-11-16 · M1 test code · Imported with `from ..milestones.m1.attention` → *relative imports only work inside a package, and `tests/` isn't one.* Put the repo root on `sys.path` and import absolutely.
- 2026-11-16 · M1 test code · Passed the torch tensors to my NumPy `attention` → *I reused the reference's inputs for both sides.* My function gets the NumPy arrays; only `F.scaled_dot_product_attention` gets tensors.
- 2026-11-16 · M1 test design · Set only `atol=1e-6` and called it absolute → *`allclose` checks |a − b| ≤ atol + rtol·|b|, and the default rtol = 1e-5 stays on.* A pure absolute check needs `rtol=0`.
- 2026-11-16 · M1 test design · Said `np.isclose()`, tolerance "relative + absolute, so overall relative" → *`isclose` returns an array, not a check, and with no `assert` the test can never fail (same as 11-02).* Use `assert np.allclose(...)`; the tolerance is a sum of the two parts, not "relative".
- 2026-11-16 · M1 test design · Said q, k, v are (B, T, H, d) → *I used the layout before the head split's transpose.* SDPA takes (B, H, T, d), as in my own 11-11 paper work.
- 2026-11-13 · M1 test design · Said d_k = d · H → *I attached √d_k to the full embedding instead of to the vectors that are actually dotted.* Each head dots two length-d rows, so d_k = d; d · H is d_model (2 hints, then told). Resolves the 11-11 "d" entry.
- 2026-11-13 · M1 test design · Said one q·k sums T terms → *I mixed up the number of rows with the length of a row.* A row has d entries (the terms of the sum); T is how many rows, hence the T × T pairs.
- 2026-11-13 · M1 test design · Said the torch reference gets its causal mask by `masked_fill` on the scores with an upper triangle of −inf → *I described my own implementation, not the reference: `F.scaled_dot_product_attention` never exposes the scores.* The mask goes in through its arguments: `attn_mask`, or `is_causal=True` (needed a hint).
- 2026-11-13 · M1 test design · Said both sides of the 1e-6 comparison should end up in float32 → *I matched torch's default instead of asking which dtype keeps rounding error below the tolerance.* Downcasting float64 adds rounding error, so both sides are evaluated in float64.
- 2026-11-11 · M1 paper · Said the scores and scaled scores keep the q/k/v shape (B, H, T, d) → *I didn't know scores = Q·Kᵀ.* The matmul contracts d, so the scores are (B, H, T, T).
- 2026-11-11 · M1 paper · Said the mask is applied by multiplying by the lower triangle → *a 0 score still gets weight after softmax (exp(0) = 1).* Masked positions must be set to −inf before the softmax.
- 2026-11-11 · M1 paper · Said T = the tokens the model is trained on and would output → *T is the sequence length in play: the positions in this input.*
- 2026-11-11 · M1 paper · Said d = the vector embedding dimension → *it's not the full embedding dimension.* Unresolved; revisit.
- 2026-11-11 · M1 paper · Said the softmax outputs (B, H, T), with the columns merged into one number → *softmax normalizes; it doesn't reduce.* The shape stays (B, H, T, T) (summing a row would always give 1).
- 2026-11-11 · M1 paper · Said the softmax runs row-wise because of the causal mask → *it's row-wise even with no mask.* Each row is one query's distribution over the keys, so the weights must sum to 1 across j.
- 2026-11-11 · M1 paper · Said the 4-D softmax iterates over the rows → *no loop needed.* Max and sum use `axis=-1, keepdims=True` and broadcasting does every row.
- 2026-11-11 · M1 paper · Gave the per-row max a (B, H, T) shape → *dims line up from the right, so T lands on the column axis.* It needs (B, H, T, 1).
- 2026-11-11 · M1 paper · Said row T−1 has "mostly no zeros" → *exp of a finite number is > 0.* Every entry is nonzero; only −inf (or float underflow at a gap over ~745) gives 0.

## Math must-have 1: matmul shapes

- 2026-11-09 · fluency 1 · Called `np_array.view((2,3,2,4))` to reshape → *assumed NumPy `.view` works like torch's.* NumPy's `.view` reinterprets the dtype; reshaping is `.reshape` (torch `.view` takes a shape).
- 2026-11-09 · fluency 1 · Checked only `.shape` after `reshape` / `contiguous().view`, then only `t8 == t9` → *two outputs agreeing (or the right shape) doesn't prove the values landed in the right place.* Check against the source with the index rule: `t8[b,t,h·d+j] == t7[b,t,h,j]`.
- 2026-11-09 · fluency 1 · Caught the expected `.view` failure with `except Exception` → *a broad catch passes on any bug.* Catch the specific error (`RuntimeError`).
- 2026-11-07 · Jacobian revision · Swapped the i = j and i ≠ j softmax cases (formulas right, labels wrong) → *didn't check by plugging δ = 1 / δ = 0 into pᵢ(δᵢⱼ − pⱼ).*
- 2026-11-07 · Jacobian revision · Wrote the softmax J as `p*1 − diag(pᵢpⱼ)` → *made pᵢpⱼ a diagonal.* pᵢpⱼ is nonzero everywhere: it's the outer product ppᵀ, so J = diag(p) − ppᵀ.
- 2026-11-07 · Jacobian revision · Said "dpᵢ/dz = Σⱼ ∂pᵢ/∂zⱼ" in the backprop chain → *summed over the wrong index (same as 10-24).* ∂pᵢ/∂z is a row of J, not a sum; the sum runs over the middle variable: ∂L/∂zⱼ = Σᵢ (∂L/∂pᵢ)(∂pᵢ/∂zⱼ).
- 2026-11-07 · Jacobian revision · Said J's rows get "multiplied with the input values" → *J multiplies a nudge (dp = J dz) or an upstream gradient (Jᵀg), never z itself.* Jz only looks right for linear f.
- 2026-11-07 · must-have 5 · Wrote `np.log(np.sum(np.exp(z)))` inside log_softmax again → *same slip as 11-03: shifted outside the log but not inside.* Passed only because m = 0 for the test input; a shift-invariance test (z vs z + 1000) caught it.
- 2026-11-07 · must-have 5 · Converted ln → log₁₀ as `ln p * ln 10` → *inverted change of base.* log₁₀ x = ln x / ln 10; a bigger base gives a smaller log. The base-10 gradcheck caught it.
- 2026-11-07 · must-have 5 · Said "log of 0 is NaN" → *mixed up −inf and NaN.* log 0 = −inf; the NaN comes from y₄ · log p₄ = 0 · (−inf).
- 2026-11-07 · must-have 5 · Said CE for z_bad "should be 4", via y[4] → *dropped the log and slipped the index.* It's log 4, from the target term y[3].
- 2026-11-03 · must-have 5 · Wrote logsumexp as `np.log(np.sum(np.exp(z)))` after already subtracting m outside → *I shifted outside the log but not inside it.* That brings back overflow and makes every log pᵢ off by m (it only looked right because m = 0). It must be `np.exp(z - m)`.
- 2026-11-03 · must-have 5 · Wrote CE loss as Σ yᵢ log pᵢ → *dropped the minus.* It's −Σ yᵢ log pᵢ; without the minus the loss is negative and descent goes the wrong way.
- 2026-11-03 · must-have 5 · Gave log p₄ = −log 4 for z = [0, 0, 0, 0, −2000] → *I used the zeros' value for the −2000 entry.* log p₄ = −2000 − log 4; −log 4 is log p₃ (the target, so loss = log 4).
- 2026-11-03 · must-have 5 · Said log(a/b) = log a + log b → *flipped the log rule's sign.* Division becomes subtraction: log a − log b.
- 2026-11-03 · must-have 2 recall · Off-diagonal Jᵢⱼ = pᵢpⱼ → *dropped the minus.* It's −pᵢpⱼ: raising zⱼ pushes every other pᵢ down, and the minus is what makes rows sum to 0.
- 2026-11-03 · pattern · Three dropped/flipped minus signs in one session (also 10-31) → *sign slips are my most common error.* Before finalizing any derivation, re-check every sign.

- 2026-11-02 · must-have 4 · Fixed a flaky rtol by changing N, d_k and rtol together (10×N with 10×d, then N = 1M with rtol 0.06) → *I stacked fixes without re-checking what the test still tests.* Scaling d moved the test points off my predictions, and N = 1M with rtol 0.06 is ~40σ, too loose to catch a 5% bug. Change one knob, then re-derive the tolerance.
- 2026-11-02 · must-have 4 · `np.allclose(out2, 1)` on the scaled scores → *I compared the array to the predicted variance instead of computing the variance.* Every one of 10k N(0, 1) scores had to be within 4% of 1. The prediction was about `np.var(out2)`, a single number.
- 2026-11-02 · must-have 4 · Wrote `np.isclose(var, d, rtol=...)` with no `assert` → *I treated computing the check as checking.* The bool was thrown away, so the test could never fail (same trap as printing). Make the test fail on purpose once to prove it can.
- 2026-11-02 · must-have 4 · First script had N = 1000 pairs at d = 10000 → *I mixed up sample count and vector length.* N = how many (q, k) experiments (only sets accuracy); d_k = the vector length (sets the expected answer).
- 2026-11-02 · must-have 4 · √512 = 4√2 → *arithmetic slip factoring 512.* 512 = 256 · 2, so 16√2 ≈ 22.6. Sanity check caught it: Var grew 8×, so std can't shrink below 8.
- 2026-10-31 · must-have 3 · Moved −1/(Ns) out as 1/s and kept the bracket as it was (needed a hint) → *the minus sign was dropped while pulling out the 1/N.* It's (−1/s)[…].
- 2026-10-31 · must-have 3 · Vector form tried as g(1 − N), then (g·x̂)(x̂ + 𝟙), then (g·(x̂ + 𝟙))x̂ → *g·𝟙 got treated as the vector g, then attached to the wrong vector.* g·𝟙 = Σgᵢ is a scalar, so the term is (g·𝟙)𝟙: the same number in every entry.
- 2026-10-31 · must-have 3 · Wrote Σᵢ[gᵢx̂ᵢx̂ⱼ + 1] (needed a hint) → *the +1 lost its gᵢ.* gᵢ(1 + x̂ᵢx̂ⱼ) expands to gᵢ + gᵢx̂ᵢx̂ⱼ, so that term sums to Σgᵢ, not N.
- 2026-10-31 · must-have 3 · Expanded the sum to (−1/(Ns))[Σgᵢx̂ᵢx̂ⱼ + gⱼ], then [… − Ngⱼ] → *the −1 term was mixed up with the δᵢⱼ term.* δᵢⱼ picks out gⱼ (giving Ngⱼ), but the −1 hits every i, so it gives Σᵢgᵢ.
- 2026-10-31 · must-have 3 · First ∂x̂ᵢ/∂xⱼ = (1/s)[(δᵢⱼ − μ) − (2/N)x̂ᵢx̂ⱼ] → *wrote μ where ∂μ/∂xⱼ = 1/N belongs, and kept the 2 from ∂σ²/∂xⱼ.* The 1/(2s) from differentiating √ cancels the 2, which gives (1/(Ns))[Nδᵢⱼ − 1 − x̂ᵢx̂ⱼ].

- 2026-10-29 · drill 03 #11 · Passed f as a matrix (`f @ x`, `f.shape[0]`) → *I thought of f as data, but it's a function of x.* Only linear maps are matrices, and #2, #3, #9 aren't linear.
- 2026-10-29 · drill 03 #11 · Scaled the perturbed inputs by 1/(2h) → *I put the divide on the input instead of on the output difference.* It passed the linear #1 test by accident.
- 2026-10-29 · drill 03 #11 · An integer x gave J ≈ 5·10⁴ → *I assumed `+= 1e-5` works on any array, but an int array truncates it silently.* Fix it inside the function, not at the call site.
- 2026-10-29 · drill 03 #11 · Wrote J[i], then J[j], for a column → *I thought the index name picks the axis, but J[k] is always a row.* A column is J[:, j].
- 2026-10-29 · drill 03 #11 · Analytic #2 J written as `2*x`, a vector, again (same mistake as 10-26) → *I wrote only the diagonal.* It is diag(2x).
- 2026-10-26 · drill 03 #2 · Wrote J = [2, −4, 6] for elementwise x² → *I wrote only the diagonal, as a vector.* f: ℝ³ → ℝ³ has a 3 × 3 J: diag(2, −4, 6), zeros off the diagonal.
- 2026-10-24 · must-have 3 · Wrote ∂L/∂x_j = (1/aD) Σ_j g γ_i (…) → *I mixed up the fixed index and the summed index.* j is fixed (it's the output gradient's index), so sum over i, and every factor of path i takes i: gᵢγᵢ.
- 2026-10-24 · must-have 3 · Off-diagonal ∂x̂ᵢ/∂x_j used x̂² → *I copied the diagonal case.* For i ≠ j the term is x̂ᵢx̂ⱼ.
- 2026-10-24 · must-have 3 · ∂σ²/∂x_j had an extra −σ² → *the idea (every term depends on x_j through μ) was right, but I added up the i ≠ j terms wrong.* Σ(xᵢ − μ) = 0, so the answer is 2(x_j − μ)/D.
- 2026-10-24 · must-have 3 · Said ∂L/∂x = γ → *I forgot the upstream g and stopped at x̂.* γ ⊙ g is ∂L/∂x̂; x̂ → x still mixes every input through μ and σ.
- 2026-10-22 · drill #12 · Said `x @ x.T` is valid "if B == T == C" → *I took a sufficient condition for the exact one.* Exact: T == C and B, C broadcast. Bigger lesson: even when it runs, the result is wrong.
- 2026-10-22 · drill #10 · Tested the loop with all-ones inputs → *I treated "allclose is True" as proof, but with all-ones inputs every entry = C, so wrong indexing passes too.* Always test with random inputs.
- 2026-10-21 · drill #12 · Gave (B, C, T) for `x @ x.transpose(0, 2, 1)` → *I gave the shape of the transposed operand instead of the product.* Answer: (B, T, T). Also, NumPy `.T` reverses **all** axes.
- 2026-10-21 · drill #11 · Said `out[b,h,i,j]` = "value for that token" → *I thought of the output as per-token, but the two free indices i, j make it a pair score.* "Value" is V, a separate tensor.
- 2026-10-21 · drill #7 · Said (2,5,3,4) @ (2,4,7) → (2,5,3,7), thinking the 5 broadcasts → *I lined batch dims up from the left; they line up from the right.* 5 vs 2, neither is 1, so it's an error.
- 2026-10-20 · einsum · Called b, h "broadcast" in `bhid,bhjd->bhij` → *I mixed up "carried through" (matched in both inputs and the output) with broadcasting (stretching a size-1 or missing dim).*
- 2026-10-20 · einsum · Wrote `bhtd,bhtd->bhtt` → *I thought einsum letters name sizes; they name axes.* The query position and key position are different axes (i, j) even though both have size T.
