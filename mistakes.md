# Mistakes log

Format: date · item · what I said → *why my rule was wrong*. Newest first.

## Math must-have 1: matmul shapes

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
