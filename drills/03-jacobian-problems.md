# Drill 03: Jacobian + multivariable chain rule

Do every problem on paper first, then check it in NumPy. Answers go in `03-jacobian-answers.md` once verified.

Notation: for f: ℝⁿ → ℝᵐ, J[i, j] = ∂fᵢ/∂x_j. Upstream gradient g = ∂L/∂f.

## Level 1: build the Jacobian by hand

1. f(x) = A x, with A = [[1, 2, 0], [0, −1, 3]] and x ∈ ℝ³. Shape of J? Write J.
2. f(x) = x² (elementwise), x ∈ ℝ³. Write J at x = (1, −2, 3).
3. f(x) = (x₁x₂, x₂ + x₃, x₁²). Write J at x = (1, 2, 3).
4. f(x) = x − mean(x), x ∈ ℝ³. Write J (it does not depend on x; say why).

## Level 2: backprop through one Jacobian

5. Shapes: f: ℝ⁵ → ℝ³. Shape of g? Of J? Of ∂L/∂x? Why is it Jᵀg and not Jg?
6. For #3 at x = (1, 2, 3) with g = (1, −1, 2): compute ∂L/∂x as Jᵀg. Then compute ∂L/∂x₁ again by listing every path from x₁ to L. Same?
7. y = γ ⊙ x (elementwise), x, γ ∈ ℝ³. Write J. Write ∂L/∂x in terms of g and γ. Where did the sum go?
8. For #4 with g = (3, 0, −3): compute ∂L/∂x.

## Level 3: chaining

9. x ∈ ℝ³ → h = A x (A from #1) → y = h² (elementwise) → L, with g = ∂L/∂y = (1, 1) at x = (1, 1, 1).
   (a) Build the total Jacobian ∂y/∂x as a product of two Jacobians and apply its transpose to g.
   (b) Backprop step by step: g → ∂L/∂h → ∂L/∂x, never forming the total Jacobian.
   Same answer? Which order of multiplication did each method use?
10. Which of these have a diagonal Jacobian and which a dense one: ReLU, softmax, x − mean(x), γ ⊙ x + β, A x, x / ‖x‖? One-line reason each.

## Level 4: NumPy

11. Write `numerical_jacobian(f, x, h)` using central differences, one column per input. Verify your paper answers for #2, #3, #4 and #9's total Jacobian. Use random inputs too, not just the ones given.
