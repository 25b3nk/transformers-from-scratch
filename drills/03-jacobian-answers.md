# Drill 03: answers

Convention: J[i, j] = ∂fᵢ/∂xⱼ. Rows are outputs and columns are inputs. g = ∂L/∂f is a column vector.

## Level 1

Not logged here.

## Level 2

**5.** f: ℝ⁵ → ℝ³ (worked 2026-10-27).
- x: 5×1. y: 3×1. f has 3 component functions, fᵢ: ℝ⁵ → ℝ.
- g = ∂L/∂y: 3×1. L is a scalar, so there is one partial ∂L/∂yᵢ per output. A gradient of a scalar has the same shape as the thing it is taken with respect to.
- J: 3×5, with one row per output and one column per input.
- ∂L/∂x: 5×1, the same shape as x.
- Why Jᵀg: by the chain rule, ∂L/∂xⱼ = Σᵢ gᵢ · ∂fᵢ/∂xⱼ. The sum runs over the **outputs i** with j fixed, so it walks down **column j** of J. Transposing J turns its columns into rows: (5×3)(3×1) = 5×1. Jg would be (3×5)(3×1), which is a shape error.

**6.** f(x) = (x₁x₂, x₂ + x₃, x₁²) at x = (1, 2, 3), g = (1, −1, 2). Checked in NumPy on 2026-10-27.
- J = [[2, 1, 0], [0, 1, 1], [2, 0, 0]]
- ∂L/∂x = Jᵀg = **[6, 0, −1]**
- Paths from x₁ to L: through f₁, g₁·x₂ = 2. Through f₂, 0, because f₂ does not use x₁. Through f₃, g₃·2x₁ = 4. The total is 6, which matches.
- Takeaway: Jᵀg is the "sum over every path" for all xⱼ at once.
- NumPy note: with a 1-D g, `J.T @ g` is enough. Transposing a 1-D array does nothing.

**7.** y = γ ⊙ x, with x, γ ∈ ℝ³. Worked 2026-10-27.
- J = diag(γ) = [[γ₁, 0, 0], [0, γ₂, 0], [0, 0, γ₃]]. Each yᵢ = γᵢxᵢ depends only on its own xᵢ.
- ∂L/∂x = Jᵀg = **γ ⊙ g**. Because J is diagonal, Jᵀ = J.
- Where the sum went: in Σᵢ gᵢ · ∂yᵢ/∂xⱼ, every term with i ≠ j is 0, so only gⱼγⱼ is left.
- Takeaway: any elementwise op has a diagonal J, so its backward pass is an elementwise multiply. You never build the n×n matrix.

**8.** f(x) = x − mean(x), with x ∈ ℝ³ and g = (3, 0, −3). Worked 2026-10-27.
- J = I − (1/3)𝟙𝟙ᵀ = [[2/3, −1/3, −1/3], [−1/3, 2/3, −1/3], [−1/3, −1/3, 2/3]]. The matrix is dense because every yᵢ depends on every xⱼ through the mean.
- ∂L/∂x = Jᵀg = **[3, 0, −3]**.
- Why g comes back unchanged: J is symmetric, so Jᵀg = g − mean(g)·𝟙, and mean(g) = 0 here.
- Takeaway: the backward pass of mean-centering is mean-centering g. This shows up again in the LayerNorm backward pass.
