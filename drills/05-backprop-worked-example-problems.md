# Drill 05: backprop worked example (gradients vs Jacobians)

Added 2026-11-07 after the Jacobian revision. Prompts only; write answers in `05-backprop-worked-example-answers.md`.

Setup: x = [1, 2] (d = 2), W = [[0.1, 0.2], [0.3, −0.1], [0.0, 0.5]] (3×2), z = Wx, p = softmax(z), y = [0, 0, 1], L = −Σᵢ yᵢ log pᵢ.

1. Derive ∂L/∂z = p − y on paper from the **full sum** L = −Σᵢ yᵢ log pᵢ (not just −log p_y). Use Σyᵢ = 1. Check every sign.
2. Name each object and its shape: ∂L/∂p, J = ∂p/∂z, ∂L/∂z, ∂L/∂W. Which ones are gradients and which is a Jacobian?
3. Write ∂L/∂zⱼ as a sum. Which index is fixed and which is summed (the middle variable)? Why does Jᵀ appear?
4. Show why the sum collapses for CE (only the p_y path survives) and for an elementwise layer (only i = j survives).
5. By hand (3 decimals): z, p, L, g_p = ∂L/∂p, J, g_z = Jᵀ g_p, and check g_z = p − y.
6. ∂L/∂W = g_z xᵀ: derive it from ∂L/∂Wₖₗ = Σⱼ (∂L/∂zⱼ)(∂zⱼ/∂Wₖₗ). Why is it an outer product?
7. Show Σⱼ (∂L/∂z)ⱼ = 0 two ways: from p − y, and from 𝟙ᵀJᵀg = (J𝟙)ᵀg.
8. NumPy: assert every hand value from #5, and gradcheck ∂L/∂W with `numerical_jacobian`.
