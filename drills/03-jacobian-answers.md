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

## Level 3

**9.** x ∈ ℝ³ → h = Ax → y = h² (elementwise) → L, with A = [[1, 2, 0], [0, −1, 3]], x = (1, 1, 1), g = (1, 1). Worked on paper 2026-10-28. NumPy-verified 2026-10-29 (#11).
- Forward: h = (x₁ + 2x₂, −x₂ + 3x₃) = (3, 2).
- Local Jacobians: ∂h/∂x = A (2×3). ∂y/∂h = D = diag(2h) = [[2h₁, 0], [0, 2h₂]] = [[6, 0], [0, 4]] (2×2). It is diagonal because each yᵢ depends only on its own hᵢ.
- **(a) Total Jacobian.** J = ∂y/∂x = D·A = [[2(x₁ + 2x₂), 4(x₁ + 2x₂), 0], [0, −2(−x₂ + 3x₃), 6(−x₂ + 3x₃)]] = [[6, 12, 0], [0, −4, 12]] at x = (1, 1, 1). Then ∂L/∂x = Jᵀg = **[6, 8, 12]**, which is the column sums of J because g = (1, 1).
- **(b) Step by step.** ∂L/∂h = Dᵀg = (6, 4). Then ∂L/∂x = Aᵀ(6, 4) = **[6, 8, 12]**. Same answer.
- Order of multiplication:
  - (a) is (AᵀDᵀ)g. It multiplies Jacobian × Jacobian first, then applies the result to g.
  - (b) is Aᵀ(Dᵀg). It only multiplies a Jacobian by a vector, carrying the vector backward. This is a vector-Jacobian product.
- Why backprop uses (b): cost. With x, h, y all 1000-dim:
  - (a): the intermediate AᵀDᵀ is 1000×1000, about 10⁹ muls, plus 10⁶ to apply it to g.
  - (b): the intermediate Dᵀg is 1000×1, about 10⁶ muls, plus 10⁶ for Aᵀ(·).
  - Because D is diagonal, Dᵀg = 2h ⊙ g takes only 1000 muls. Backprop never stores D as a matrix, only h.
- **In my own words:**
  - Click: always line up the matrices in the reverse order of gradients at L -> y -> h -> x. If I write the y in terms of y1, y2, etc, where y1 is a function of xi, and then try to find the jacobian where J[i,j] = dy_i/dx_j, this is the trick to find jacobian. The transpose of jacobian is because dL/dxj = Sum of (g_i * dy_i/dx_j) over i.
  - Why backprop goes in order (b): due to lesser number of multiplications involved when a lower dimension multiplies first, which is g
  - What still feels shaky: the transpose part in jacobian before multiplying
- Mistakes made along the way:
  - Wrote ∂L/∂x = Jᵀ, dropping g. A gradient is a vector, not a matrix.
  - Wrote ∂y/∂h = 2h. That is a vector, not the Jacobian diag(2h).
  - Put an extra transpose in (a)'s order expression.
  - Wrote Dg instead of Dᵀg. This is harmless here only because D is diagonal.

**10.** Diagonal vs dense Jacobian. Worked 2026-10-29: 5/6 right on the first try. The test for each: write yᵢ out, then check which xⱼ it depends on.

| Op | yᵢ | J | Why |
|----|----|---|-----|
| ReLU | max(0, xᵢ) | diagonal | yᵢ depends only on xᵢ |
| softmax | e^{xᵢ} / Σⱼ e^{xⱼ} | dense | the denominator uses every xⱼ |
| x − mean(x) | xᵢ − (1/n)Σⱼ xⱼ | dense | the mean uses every xⱼ (see #8) |
| γ ⊙ x + β | γᵢxᵢ + βᵢ | diagonal | elementwise, so only xᵢ (see #7) |
| Ax | Σⱼ Aᵢⱼxⱼ | dense | J = A, which mixes all xⱼ in general. It is diagonal only if A is |
| x / ‖x‖ | xᵢ / √(Σⱼ xⱼ²) | dense | the norm in the denominator uses every xⱼ |

- Mistake: first called x / ‖x‖ diagonal because it "looks elementwise." Fixed by writing out y₁ = x₁ / √(x₁² + x₂²) with x = (3, 4).
- **In my own words:**
  - Click: if y_i depends only on x_i, then the jacobian is diagonal else not diagonal
  - What still feels shaky: need to check dependency without assuming things whether any part of equation has dependencies from other indices of x

## Level 4

**11.** `numerical_jacobian(f, x, h=1e-5)` in `code/drills/03_layernorm.py`. Worked 2026-10-29.
- Central differences, one column per input: J[:, j] = (f(x + h·eⱼ) − f(x − h·eⱼ)) / 2h. The number of rows m comes from calling f(x) once.
- Verified: at the given points, #2 diag(2, −4, 6) at (1, −2, 3), #3 [[2, 1, 0], [0, 1, 1], [2, 0, 0]] at (1, 2, 3), #4 I − (1/3)𝟙𝟙ᵀ, and #9 [[6, 12, 0], [0, −4, 12]] at (1, 1, 1) all match the paper answers. Then each analytic J (as a function of x) is asserted with `np.allclose` against the numerical J at a random x.
- Mistakes made along the way:
  - Passed f as a matrix (`f @ x`, `f.shape[0]`). That only works for linear f. f has to be a callable.
  - Applied 1/(2h) to the perturbed *inputs* instead of the output difference. The #1 test passed anyway because f was linear.
  - Integer x: `x_plus[j] += 1e-5` truncates silently, so J came out as garbage (about 5·10⁴). Fixed inside the function with `x.astype(float)`, not at the call site.
  - Wrote J[i] for the column, then J[j]. Both select a row in NumPy; a column is J[:, j].
  - Analytic #2 written as `2*x` (a vector) again, instead of diag(2x). Analytic #3 row 1 written as [1, 1, 0] instead of [0, 1, 1].
  - Checked #3 at #2's point (1, −2, 3) instead of (1, 2, 3).
