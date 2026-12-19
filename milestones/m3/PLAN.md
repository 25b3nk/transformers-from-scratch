# M3 · LayerNorm, MLP, pre-norm block (NumPy)

Planned 2026-12-04. Estimate 1.5–3 h.

## Problem statement

Write LayerNorm, the MLP and one pre-norm transformer block in NumPy, reusing M2 `mha`. Residual connections around attention and around the MLP. Optional causal flag passed through to `mha`.

## Acceptance test (from the spec)

1. LayerNorm matches `nn.LayerNorm`.
2. Block output shape equals input shape.

## Step 1: paper first (before any code)

Input `x` of shape `(B, T, C)`. Use B=2, T=5, C=12, H=3 for concrete numbers (same as M2).

1. **LayerNorm forward.** Over which axis are the mean and variance taken? Shapes of μ, σ² (with keepdims), γ, β and the output. Is ε inside or outside the √? Biased (÷N) or unbiased (÷N−1) variance: which one does `nn.LayerNorm` use, and does it matter at 1e-6?
2. **Wrong axis.** If you normalise over axis 0 (batch) or axis 1 (T) by mistake, what goes wrong in meaning? With B=2, T=5, C=12, does the shape still come out right? Does the test catch it?
3. **`nn.LayerNorm` defaults.** Default `eps`, and how `weight` / `bias` are initialised. What does that mean for how the test should set γ and β? (Think of the M2 bias lesson.)
4. **Reuse.** `code/drills/03_layernorm.py` already has a `layernorm`. Is it the same function the block needs (γ, β, any number of leading dims)? Copy it, import it, or rewrite it?
5. **MLP.** Shape at every step: `x` → first linear → activation → second linear. Weight and bias shapes for both linears. Hidden width?
6. **Activation.** Which activation does GPT-2 use? Torch has two versions of it (`F.gelu(approximate=…)`). Write the formula for the one you pick. Do the two versions agree to 1e-6?
7. **Pre-norm block.** Write the block as two lines of math. Where does each residual start and end? Draw post-norm next to it, then say why GPT-2 moved the LayerNorm (what does the residual path look like in each, for the gradient?).
8. **Why shape in = shape out.** Give two reasons the block must keep `(B, T, C)`.
9. **Parameter count.** Formula per block (2 LayerNorms + MHA + MLP, all with biases) in terms of C. Evaluate at C=12, then at C=128 × 4 layers, and compare with the spec's ~0.8M (what's still missing from the full model?).
10. **Test strength.** The spec's block test checks only the shape. Name two bugs that would pass a shape-only test. What extra check would catch them, and what torch modules would you compose for the reference (only in tests)?

Send the predictions for a check before running anything.

**Progress:** Q1–Q4 done 2026-12-04. Q5–Q10 done 2026-12-06, so **Step 1 DONE**. Locked for Step 2: hidden width 4C, GELU `approximate='tanh'` on both sides (the two versions differ by more than 1e-6), block = 12C² + 13C params, block test = `allclose` vs a composed torch reference (2× `nn.LayerNorm`, `nn.MultiheadAttention`, 2× `nn.Linear`, `nn.GELU(approximate='tanh')`), not shape only. Next: Step 2, `tests/test_m3.py`.

## Step 2: write the test (`tests/test_m3.py`)

- [x] LayerNorm vs `nn.LayerNorm` (float64, random γ/β copied in, `no_grad`), `assert np.allclose(atol=1e-6, rtol=0)`
- [x] MLP vs composed `nn.Linear` → `nn.GELU(approximate='tanh')` → `nn.Linear` (float64; `W.T` copied into `.weight` until 2026-12-11, direct copy since `mlp` moved to torch layout), `allclose(atol=1e-6, rtol=0)`. Test bugs fixed on the way: `torch.numpy`, missing transpose, float32 `Linear`, `dtype` on GELU, missing `x` arg
- [x] Block check vs composed torch reference (as decided in Q10); block shape test (done 2026-12-11: `_test_block(causal)` asserts value + shape, called by `test_block_causal` / `test_block_no_mask`, shape assert first)
  - Decided 2026-12-11: `block(x, W_in, b_in, W_out, b_out, W1, b1, W2, b2, g1, be1, g2, be2, n_heads, causal=False)`, flat. 3 tests: no-mask, causal (bool `triu(ones(T,T), k=1)`, True = masked, as `attn_mask`), shape (`np.allclose` broadcasts, so a separate shape assert is needed). Reference: `x1 = x + attn(ln1(x), ln1(x), ln1(x))[0]`, `out = x1 + l2(gelu(l1(ln2(x1))))`, `batch_first=True`.
  - Layout switch 2026-12-11: `mlp` moves to torch layout (`x @ W.T`), so W1 (4C, C), W2 (C, 4C), copied into `nn.Linear.weight` directly, same as `mha`. `test_mlp` updated to match.
- [x] Distinct sizes (B, T, C, H all different): B=2, T=7, C=12, H=4
- [x] Predict the first run, watch it fail before writing code (LayerNorm: predicted ModuleNotFoundError, seen 2026-12-08; MLP: predicted ModuleNotFoundError, seen 2026-12-09; block: predicted 5 fail with ModuleNotFoundError, saw 4 (shape test folded into the value tests), 2026-12-11)

## Step 3: write the code (`milestones/m3/`)

- [x] Shape asserts + shape comments on every tensor line (done 2026-12-19)
- [x] Pass, then break one thing on purpose (wrong LN axis, residual dropped, post-norm) and predict the failure (done 2026-12-19: `ddof=1`, predicted layernorm + both block tests fail, seen)

## Step 4: close the session

- [x] Actual hours + session-log line in `_tracking`, README row, spec doc tick + Progress-log row, `mistakes.md` / `clicks.md`, commit

## Rules

- No AI-written code and no reference code. Claude only quizzes and reviews.
- 45-minute stuck rule.
