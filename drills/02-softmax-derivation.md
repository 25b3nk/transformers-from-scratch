# Must-have 2: softmax Jacobian derivation

> **Quick revision (the 5 lines to remember)**
>
> 1. pᵢ = e^{zᵢ} / S, where S = Σₖ e^{zₖ}
> 2. **Jᵢⱼ = ∂pᵢ/∂zⱼ = pᵢ(δᵢⱼ − pⱼ)**: diagonal pᵢ(1 − pᵢ), off-diagonal −pᵢpⱼ
> 3. **J = diag(p) − ppᵀ**, which is symmetric
> 4. **Rows sum to 0** (J𝟙 = 0), so adding a constant to every z changes nothing
> 5. With cross-entropy: **∂L/∂z = p − y**

**Status**
- 2026-10-23: first derived on paper (notes never written up). p − y gradchecked in `code/drills/02_softmax.py` (max err ~1e-11).
- 2026-11-02: re-derived and written up from that session's answers.
- The Jacobian itself is not NumPy-verified yet (see [Next](#next-code)).

**Convention:** J[i, j] = ∂pᵢ/∂zⱼ. Row i = output pᵢ, column j = input zⱼ.

---

## 1. Setup (one row, n scores)

| Symbol | Meaning |
|--------|---------|
| z | scores (logits), length n |
| S = Σₖ e^{zₖ} | normaliser |
| pᵢ = e^{zᵢ} / S | softmax output, Σᵢ pᵢ = 1 |
| δᵢⱼ | 1 if i = j, else 0 |

## 2. Pieces

| Derivative | Result | Why |
|------------|--------|-----|
| ∂S/∂zⱼ | e^{zⱼ} | only the k = j term of the sum depends on zⱼ |
| ∂e^{zᵢ}/∂zⱼ | δᵢⱼ · e^{zᵢ} | the numerator depends on zⱼ only when i = j |

## 3. Derivation

**Step 1, quotient rule (both cases at once):**

∂pᵢ/∂zⱼ = (1/S²) · [ δᵢⱼ · S · e^{zᵢ} − e^{zᵢ} · e^{zⱼ} ]

**Step 2, split into two fractions and rewrite in p:**

| Term | Becomes |
|------|---------|
| δᵢⱼ · S · e^{zᵢ} / S² = δᵢⱼ · e^{zᵢ}/S | δᵢⱼ pᵢ |
| e^{zᵢ} · e^{zⱼ} / S² | pᵢ pⱼ |

**Step 3, result:**

> **Jᵢⱼ = pᵢ(δᵢⱼ − pⱼ)**
>
> - i = j (diagonal): pᵢ(1 − pᵢ)
> - i ≠ j (off-diagonal): −pᵢpⱼ

**Equivalent form.** I first wrote pⱼ(δᵢⱼ − pᵢ). It is the same thing:
- pⱼ(δᵢⱼ − pᵢ) = δᵢⱼpⱼ − pᵢpⱼ
- pᵢ(δᵢⱼ − pⱼ) = δᵢⱼpᵢ − pᵢpⱼ
- δᵢⱼ is zero unless i = j, so δᵢⱼpⱼ = δᵢⱼpᵢ.

## 4. Matrix form

> **J = diag(p) − ppᵀ** (p as a column vector)

- δᵢⱼpᵢ → diag(p)
- pᵢpⱼ → outer product ppᵀ

## 5. Properties

| Property | Proof (one line) | Why it matters |
|----------|------------------|----------------|
| **Symmetric** (Jᵀ = J) | diag(p)ᵀ = diag(p), (ppᵀ)ᵀ = ppᵀ. Element-wise: −pᵢpⱼ = −pⱼpᵢ; the diagonal needs no check | Jᵀg = Jg in backprop |
| **Rows sum to 0** (J𝟙 = 0) | Σⱼ pᵢ(δᵢⱼ − pⱼ) = pᵢ(1 − Σⱼpⱼ) = pᵢ(1 − 1) = 0 | Same blind-to-a-constant property as LayerNorm |
| **Shift invariance** | e^{zᵢ+c} / Σₖe^{zₖ+c} = e^c·e^{zᵢ} / (e^c·S) = pᵢ | Softmax sees only differences, so subtracting max(z) is safe (must-have 5) |
| **Saturation** | p near one-hot: winner 1·(1 − 1) ≈ 0, loser rows ≈ 0, so J ≈ 0 | Vanishing gradients, hence the √d_k scaling (must-have 4) |

**Shift invariance, by example:** softmax([1, 2, 3]) = softmax([101, 102, 103]) ≈ [0.09, 0.24, 0.67].

**Shift invariance, through J:** Δp ≈ J·Δz. A shift is Δz = c𝟙, so Δp ≈ c·J𝟙 = 0.

## 6. Link to softmax + cross-entropy (10-23)

- Backprop: ∂L/∂z = Jᵀg, where g = ∂L/∂p.
- With cross-entropy, this simplifies to **p − y** (derived and gradchecked on 10-23).
- J is symmetric, so its columns also sum to 0, which means Σⱼ ∂L/∂zⱼ = 0. Check: Σp − Σy = 1 − 1 = 0.

## 7. Overflow (why max-subtraction exists)

| dtype | e^z = inf when z > |
|-------|--------------------|
| float64 (NumPy default) | ~709 |
| float32 (PyTorch default) | ~88.7 |
| float16 (mixed precision) | ~11 |

- One `inf` in the sum makes pᵢ = inf/inf = **NaN**. All very negative z gives 0/0 = NaN.
- Subtracting max(z) makes the largest exponent e⁰ = 1, so nothing overflows and S ≥ 1.
- It does **not** stop small p underflowing to 0, so log(p) = −inf, which is the `0 · log 0` NaN. Log-softmax fixes that (must-have 5).

---

## Self-test (cover the answers and recall)

<details><summary>1. What is ∂S/∂zⱼ?</summary>

e^{zⱼ}
</details>

<details><summary>2. Write Jᵢⱼ in terms of p, and its diagonal and off-diagonal cases.</summary>

pᵢ(δᵢⱼ − pⱼ). Diagonal pᵢ(1 − pᵢ), off-diagonal −pᵢpⱼ.
</details>

<details><summary>3. Matrix form of J?</summary>

diag(p) − ppᵀ
</details>

<details><summary>4. Why is J symmetric?</summary>

diag(p) and ppᵀ are both symmetric. Element-wise, −pᵢpⱼ = −pⱼpᵢ.
</details>

<details><summary>5. What does each row of J sum to, and what does that mean?</summary>

0. Adding the same constant to every score doesn't change p (shift invariance).
</details>

<details><summary>6. What is J when p is one-hot, and why does that matter?</summary>

≈ 0 everywhere. Gradients vanish, which is why attention scores are scaled by √d_k.
</details>

<details><summary>7. Softmax + cross-entropy gradient?</summary>

p − y, which sums to 0.
</details>

<details><summary>8. What does max-subtraction fix, and what doesn't it fix?</summary>

It fixes overflow (inf/inf) and 0/0. It doesn't fix underflow of small p to 0, which makes log(0) = −inf. That needs log-softmax.
</details>

---

## Next (code)

In `code/drills/02_softmax.py`:

- [ ] Analytic J = diag(p) − ppᵀ matches a numerical Jacobian (central differences, like `numerical_jacobian` in drill 03)
- [ ] Assert J is symmetric and `J @ ones ≈ 0`
- [ ] Must-have 5: predict `np.exp(1000)` and `np.exp(1000) / np.exp(1000)` first, then fix the `0 · log 0` NaN with log-softmax
