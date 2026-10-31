# Must-have 3: LayerNorm gradient derivation

Re-derived on paper on 2026-10-31 (the 10-24 notes weren't to hand). Each step was checked as right or wrong during the session. The ∂x̂/∂x Jacobian (piece 3) was NumPy-verified on 2026-10-31 against `numerical_jacobian`. The simplified ∂L/∂x isn't verified yet.

Convention: J[i, j] = ∂x̂ᵢ/∂xⱼ. Upstream g = ∂L/∂x̂, so γ is already folded into g.

## Setup (one row, N features)

- μ = (1/N) Σᵢ xᵢ
- σ² = (1/N) Σᵢ (xᵢ − μ)²
- s = √(σ² + ε)
- x̂ᵢ = (xᵢ − μ) / s

## Pieces

1. ∂μ/∂xⱼ = 1/N
2. ∂σ²/∂xⱼ = (2/N)(xⱼ − μ) = (2/N) · s · x̂ⱼ
3. ∂x̂ᵢ/∂xⱼ = (1/(Ns)) · [N·δᵢⱼ − 1 − x̂ᵢx̂ⱼ]

## Chain rule (un-simplified)

∂L/∂xⱼ = Σᵢ gᵢ · ∂x̂ᵢ/∂xⱼ
       = (1/(Ns)) Σᵢ gᵢ · (N·δᵢⱼ − 1 − x̂ᵢx̂ⱼ)

## Simplifying

- Pull out the minus sign: (−1/(Ns)) Σᵢ gᵢ · (−N·δᵢⱼ + 1 + x̂ᵢx̂ⱼ)
- Split the sum: (−1/(Ns)) · [Σᵢ gᵢx̂ᵢx̂ⱼ + Σᵢ gᵢ − N·gⱼ]
- One component j, as dot products: (−1/(Ns)) · [g · (x̂ⱼx̂ + 𝟙) − N·gⱼ]
- Whole vector: **∂L/∂x = (−1/(Ns)) · [(g · x̂) x̂ + (g · 𝟙) 𝟙 − N g]**
- Using (g · 𝟙)/N = mean(g): **∂L/∂x = (−1/s) · [(g · x̂) x̂ / N + mean(g) 𝟙 − g]**

## Predictions (to assert in code)

- **∂x̂/∂x is symmetric.** Swapping i and j in piece 3 leaves it unchanged (δᵢⱼ = δⱼᵢ, x̂ᵢx̂ⱼ = x̂ⱼx̂ᵢ), so Jᵀg = Jg.
- **Σⱼ ∂L/∂xⱼ = 0.** Summing over j cancels the mean(g) and g terms, which leaves (−1/s)(g · x̂) · mean(x̂), and mean(x̂) = 0.

## Next (code, `code/drills/03_layernorm.py`)

1. ~~`layernorm(x)`, without γ and β~~ (done 10-31, mean ≈ 0 and var ≈ 1 asserted)
2. ~~Analytic ∂x̂/∂x matches `numerical_jacobian`~~ (done 10-31, `layernorm_jacobian`, loop version)
3. Assert J is symmetric (seen by eye on 10-31, not asserted yet).
4. `layernorm_backward(x, g)` with the simplified formula: it equals `J.T @ g` for a random g and sums to 0.
