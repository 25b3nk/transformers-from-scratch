# Clicks and prerequisites

Course raw material. **Click** = the explanation that made a concept land, in my own words, written the same day. **Needed first** = a prerequisite I found I was missing. These decide the chapter order.

## Math must-have 1: matmul shapes

### Needed first
- **The lingo before the shapes** (10-20). Without the words "batched matmul", "einsum", "broadcast" and "carried through", I couldn't reason about batch dims. I prepped the vocabulary first, then the shapes made sense.
- **Batch dims line up from the right** (10-21). This has to come before attention shapes make sense.

### Clicks
- (10-21) Every N-D matmul is a 2D matmul on the last two dims. Every leading dim is either carried through (matched in both) or broadcast (size 1 or missing, so it stretches).
- (10-21) **Dims line up from the right.** Compare the leading dims right to left. Each pair must be equal or have a 1, otherwise it's an error.
- (10-21) **Full rule** (completed after the #7 mistake): (1) align shapes from the RIGHT, (2) each leading dim: carried through (equal) or broadcast (one is 1/missing) — else error, (3) 2D matmul on last two dims.
- (10-21) **Einstein summation.** In einsum, letters name *axes*, not sizes. A letter in both inputs and the output is carried through. A letter missing from the output gets summed. That's why the query and key positions need different letters (i, j) even though both have size T: `bhid,bhjd->bhij`.
- (10-21) NumPy `.T` reverses ALL axes; on 2D arrays it only looks like a swap.
- (10-21) A Q·Kᵀ entry [i, j] = dot(query i, key j) = how much token i attends to token j.
- (10-21) A permutation matrix on the left swaps rows.
- (10-22) `x @ W` with a 2D W applies the same W to every one of the B·T tokens. It's the same as `reshape(B*T, C) @ W`.
- (10-22) `x @ x.T` on a 3D array can run without error and still be wrong (a silent bug). Always use `.mT` or `transpose(0, 2, 1)`.

## Math must-have 3: LayerNorm gradient

### Needed first
- **Jacobian + multivariable chain rule** (10-25). Got stuck combining the i == j and i != j cases of ∂x̂ᵢ/∂x_j, and on why ∂L/∂x_j is a sum over i. Needed: what a Jacobian is, why backprop sums down one column, and why elementwise ops (γ ⊙ x̂ + β) have no sum. Added as must-have 3a.
- **What "symmetric matrix" means** (10-31). J = Jᵀ, so Jᵢⱼ = Jⱼᵢ. I had to ask before I could answer whether ∂x̂/∂x is symmetric.

### Clicks
- (10-31) The ∂x̂/∂x matrix is symmetric: ∂x̂ᵢ/∂xⱼ = ∂x̂ⱼ/∂xᵢ, so Jᵀg = Jg.
- (10-31) In Σⱼ ∂L/∂xⱼ, the inner sum over i doesn't depend on the outer sum over j, so I can factor it out. What's left is mean(x̂) = 0 (I asked for this), so the summation is zero.
- (10-31) −N·gⱼ becomes −N·g in vector form, and the outer scaling can happen over the final vector.
- (10-31) "Layer" norm is named for the forward pass, not the zero-sum gradient. Each token is normalized over its own N features (the layer's hidden dim), unlike BatchNorm, which normalizes each feature across the batch. The zero-sum gradient comes from the "norm" part: subtracting μ makes x̂ blind to a constant added to every xⱼ, so the loss is too, and the gradient has no 𝟙 component (Σⱼ ∂L/∂xⱼ = 0). Any mean-subtracting op has this property (drill 03 #4 too).

## Math must-have 3a: Jacobian + multivariable chain rule

### Clicks
- (10-26) Drill 03 #2: elementwise x² is just f1 = x1², f2 = x2², f3 = x3². Each fᵢ has only its own xᵢ, so J is a 3 × 3 diagonal matrix, diag(2x₁, 2x₂, 2x₃), not a vector.

## Math must-have 4: why scale by √d_k

### Needed first
- **Expectation = mean** (11-02). Had to ask whether E[qᵢ] = 0 because "mean is 0". The E[·] notation needs naming before the variance derivation.
- **When variances add** (11-02). Needed a hint for Var(X + Y) = Var(X) + Var(Y) + 2Cov(X, Y), with Cov = 0 for independent terms. Independence is used twice: E[XY] = E[X]E[Y] and Var(sum) = sum of Vars.
- **Sampling noise of an estimate** (11-02). Needed σ, 3σ and rtol before writing statistical asserts: a sample variance from N draws wobbles by about √(2/N) (relative), noise shrinks like 1/√N, and rtol ≈ 3σ keeps false fails ~0.3%. Comes back in gradchecks and loss noise.

### Clicks
- (11-02) In my words: the variance of the inner product q·k is d_k, the dimension of the vectors. Because of this the max score is high, and softmax pushes it close to 1. The softmax Jacobian goes to zero for the winner as well as the losers, so we get vanishing gradients. So we reduce the variance back to 1 by dividing by √d_k.
- (11-02) N is the number of experiments, not part of the attention math. One (q, k) pair gives one score; you need many to measure a variance.

## Jacobian revision (2026-11-07)

### Clicks
- **Column = wiggle one input, see all outputs respond** (11-07). J[:, j] = ∂p/∂zⱼ, and the numeric Jacobian fills it because (f(z + h eⱼ) − f(z − h eⱼ))/2h ≈ J eⱼ, which is column j. Row J[i, :] = ∇pᵢ (one output vs all inputs). Loop index = what I wiggle = the column.
- **J @ 𝟙 = 0 via a walk** (11-07). g(t) = p(z + t𝟙) is flat (shift invariance), and by the chain rule g′ = J𝟙, so the row sums are 0. 𝟙ᵀJ = 0 is a separate fact: Σp = 1, probability only gets redistributed.
- **Why the chain rule is a sum** (11-07). (x + dx)(y + dy) = xy + y dx + x dy + dx·dy: the two strips are first order, the corner is second order and vanishes. So small effects of each input just add.

### Needed first
- **Gradient vs Jacobian, and where the sum goes in backprop** (11-07). Gradient = scalar L vs a tensor; Jacobian = one layer's map; each row of J is a gradient. In ∂L/∂zⱼ = Σᵢ (∂L/∂pᵢ)(∂pᵢ/∂zⱼ), the sum runs over the middle variable. That's why `ce_grad_analytic` (∂L/∂z) and `softmax_jacobian` (∂p/∂z) are different things.

## NumPy / PyTorch fluency: reshape vs transpose, strides (2026-11-07)

### Clicks
- **Strides = how many houses to walk per step** (11-07). Memory is one street. An array = shape + strides, and house = Σ indexₖ · strideₖ. Transpose swaps strides, nothing moves; reshape keeps the street order and regroups; `.contiguous()` copies into a new street in visiting order.
- **Two ways to check strides** (11-07). (1) Contiguous strides decrease to a final 1, and each one = the product of the shape sizes to its right: (2, 3, 2) → (6, 2, 1). (2) Transpose never invents new stride values, only reorders the existing ones: (6, 3, 1) → (6, 1, 3).
- **Splitting the last dim is always a view** (11-09). Splitting C into (H, d) doesn't change the house order, so strides (…, d, 1) always exist and no copy is needed.
- **Merging back needs H's stride == d** (11-09). After `att @ v` the output is a new contiguous (B, H, T, d) street, (24, 12, 4, 1). Transposing back gives (24, 4, 12, 1), and the stride skips houses, so `.view` fails → `.reshape` or `.contiguous().view`. If (B, H, T, d) is only a transposed view of contiguous BTHd, the transpose back is contiguous and `.view` works.

## M1: softmax + SDPA (2026-11-11)

### Clicks
- **Softmax runs row-wise, over the last axis** (11-11). In my words: after Q·Kᵀ, entry [i, j] is query i against key j, asking how much token i depends on token j. Token i can't see the future, so the −inf mask is applied row-wise, and the softmax is applied row-wise to tell us how much token i queries token j. **Right reason:** each row is one query's distribution over the keys. Output i is a weighted sum of the V rows, so query i's weights must sum to 1 across j. That makes the softmax run over the key axis (the last one). The mask isn't the reason: the softmax is row-wise even without a mask.
- **keepdims for the 4-D softmax** (11-11). Max and sum along `axis=-1, keepdims=True` give (B, H, T, 1), which broadcasts against (B, H, T, T) with no loop. A (B, H, T) max lines up from the right with the wrong axis (the columns, not the rows).
- **exp is never exactly 0** (11-11). Only −inf gives an exact 0. A finite score gets a tiny weight. Floating point underflows to 0 only when the gap from the row max is over ~745 (float64) or ~104 (float32): `[0, 0, 0, 0, −2000]` → `[0.25, 0.25, 0.25, 0.25, 0.0]`.
- **Causal rows** (11-11). Row 0 = `[1, 0, …, 0]` (it can only see itself). Row T−1 = all nonzero, summing to 1.
- (11-18) **Keep the reduced axis so it broadcasts back.** `max`/`sum` over the last axis drop it, so `(…, T)` becomes `(…,)` and lines up with the wrong axis. Adding the last dim back (`(…, 1)`) lets it broadcast over the last dim, so each row gets its own max and sum.

### Needed first
- **What "scores" means** (11-11). Scores = Q·Kᵀ, before scaling. I gave the wrong shape until I asked.
- **What T is** (11-11). T = the sequence length in play. It grows by one per generated token and ends at the stop token or the max sequence length. I had to ask.
- **What "causal weight matrix" means** (11-11). It's the softmax output with the causal mask on, T×T per batch and head. I had to ask.

## M2: multi-head attention (2026-12-02)

### Clicks
- (12-02) My two sentences (M2 pass bar): "Scale to variance 1 to avoid vanishing gradients, softmax weights average V." "Q queries how much this token depends on the other tokens that K represent, and V is the final value that is passed."
- (12-02) Softmax is needed even with no mask: raw scores can be any sign and any size, and softmax turns them into non-negative weights that add up to 1, so multiplying by V gives a weighted average.

## M3: LayerNorm, MLP, pre-norm block (2026-12-04)

### Clicks
- (12-04) Biased vs unbiased variance: "we are just finding the variance to make the mean = 0 and var = 1." LayerNorm isn't estimating a population, so it divides by N, not N−1.
- (12-06) Pre-norm vs post-norm: in pre-norm a bare I survives from the output back to the input through all L blocks, so the gradient always has a direct path. Post-norm puts a LayerNorm on the residual stream in every block, so the gradient is a product of L Jacobians and can vanish or explode.
- (12-06) Shape in = shape out is forced by the residual add. Stacking alone doesn't force it (ResNet changes width), but a width change would need a projection on the skip path, which breaks the clean I.

## M5: block in PyTorch, embeddings, sinusoidal positions, LM head (2026-12-21)

### Needed first
- **Sinusoidal positions** (12-21). Didn't know what they are at M5 Q4. Needed: why attention alone is order-blind, then the sin/cos table.

### Clicks
- (12-30) Causal mask and V: "the V of future token would be multiplied by 0 because causal mask would have made it so." V holds every token; the mask acts on the scores.
- (12-30) Same token everywhere, no positions: "since V for each token is same, it can be factored out and the sum of the softmax output is 1, so it is always same value." That is why the repeated-token test catches missing positions.
