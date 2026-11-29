# M2 · Multi-head attention vs `nn.MultiheadAttention` (NumPy)

Planned 2026-11-21. Estimate 2–4 h.

## Problem statement

Write multi-head self-attention in NumPy on top of the M1 `attention`: Q/K/V projections, split into heads, SDPA per head, merge, output projection. Optional causal mask.

## Acceptance test (from the spec)

1. Matches `nn.MultiheadAttention` once identical weights are copied in.
2. Then explain in two sentences, without looking anything up, why attention is softmax(QKᵀ/√d)V and what Q, K and V are each for.

## Step 1: paper first (before any code)

Input `x` of shape `(B, T, C)`, `C = d_model`, `H` heads, `d = C / H`. Use B=2, T=5, C=12, H=3 for concrete numbers.

1. Write the shape at every step: `x` → `q = x @ W_q + b_q` → split into heads → M1 `attention` → merge → output projection. Name the op (reshape / transpose) at each split and merge step.
2. Split: why `reshape(B, T, H, d)` then transpose, and not `reshape(B, H, T, d)` directly? Same shape — what is wrong with the values?
3. Merge after `attention`: which ops in which order? Will torch `.view` work there, and does NumPy `reshape` care?
4. `nn.MultiheadAttention` packs Q, K, V into one `in_proj_weight`. Predict its shape, which rows belong to Q / K / V, and the shape of `in_proj_bias`. Predict the shape of `out_proj.weight`.
5. `nn.Linear` computes `x @ W.T + b`, not `x @ W + b`. Given the packed weight, write (in math, not code) how you get `W_q` for your `x @ W_q` convention.
6. Head layout: inside torch, which columns of `q` (after projection) belong to head h? If you split as `reshape(B, T, d, H)` instead, does the test still pass?
7. Einsum (fluency item 2): write as einsum (a) the scores `q·kᵀ` per head, (b) the merge + output projection in one einsum, with `W_o` reshaped to `(H, d, C)`.
8. Parameter count for C=12, H=3 (all four projections, with biases). Does it depend on H?
9. Test setup: `batch_first` defaults to what, so what input shape does torch expect? What does `forward` return (how many things)? For causal: torch `attn_mask` boolean — does `True` mean "attend" or "masked out"?

Send the predictions for a check before running anything.

**Done 2026-11-23** (Q1 11-21, Q2–Q4 11-22, Q5–Q9 11-23). Mistakes in `mistakes.md`.

## Step 2: write the test (`tests/test_m2.py`)

**Done 2026-11-29.** Signature locked: `mha(x, W_in, b_in, W_out, b_out, n_heads, causal=False)`. First run: both tests `ModuleNotFoundError` as predicted. Stand-in run still to do.

- [x] Random weights in NumPy, copied into `nn.MultiheadAttention` (float64), `torch.no_grad()`
- [x] No-mask and causal cases, `np.allclose(atol=1e-6, rtol=0)` with `assert`
- [x] Distinct sizes (B, T, C, H all different, d ≠ T)
- [x] Watch it fail before writing code

## Step 3: write the code (`milestones/m2/mha.py`)

- [ ] Reuse M1 `attention`; shape asserts + shape comments on every tensor line
- [ ] Pass, then break one thing on purpose (wrong split order, Q/K slices swapped) and predict the failure

## Step 4: close the session

- [ ] Actual hours + session-log line in `_tracking`, README row, spec doc tick + Progress-log row, `mistakes.md` / `clicks.md`, commit

## Rules

- No AI-written code and no reference code. Claude only quizzes and reviews.
- 45-minute stuck rule.
