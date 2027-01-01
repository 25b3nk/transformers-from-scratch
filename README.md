# Transformers from scratch

Work in progress: a decoder-only, character-level GPT, to be trained on tiny Shakespeare. The plan is NumPy first (attention, multi-head attention, LayerNorm, the transformer block), then a PyTorch port and training, a hand-written backward pass, RoPE, and sampling with a KV cache. M1–M3, the NumPy part up to one transformer block, are done; the table below has the current status.

I write all the implementation code myself. Claude acts as a tutor: it outlined the milestones, quizzes me, gives hints when I ask, reviews my code and helps keep the logs, which is why the commits carry `Co-Authored-By: Claude` lines. No reference code until M7 passes.

This repo is also the raw material for a future blog series or short course. It keeps the drills, my wrong answers and what finally made things click, not only the finished code.

## Progress

| Part | Est. hours | Status |
|------|-----------|--------|
| Math must-have 1 · matmul shapes (batched, broadcasting) | — | Done 2026-10-22 |
| Math must-have 2 · softmax and softmax + cross-entropy gradients (→ p − y) | — | Done 2026-10-23; Jacobian write-up `drills/02-softmax-derivation.md` 2026-11-02 |
| Math must-have 3a · Jacobian + multivariable chain rule (needed first for 3) | — | Done 2026-10-29: drill 03 #1–11, paper + `numerical_jacobian` check |
| Math must-have 3 · LayerNorm gradient | — | Done 2026-11-01: derived + simplified on paper (`drills/03-layernorm-derivation.md`); ∂x̂/∂x gradchecked, symmetric; `layernorm_backward` matches Jᵀg and sums to 0 (`code/drills/03_layernorm.py`) |
| Math must-have 4 · why scale by √d_k | — | Done 2026-11-02: Var(q·k) = d_k derived on paper; `code/drills/04_sqrt_dk.py` asserts Var = d_k unscaled and 1 scaled at d_k 16/64/256 (N = 100k, rtol 0.016 ≈ 3σ, 0/50 flaky, catches a 5% error); softmax saturation shown at d_k = 512 |
| Math must-have 5 · softmax max-subtraction | — | Done 2026-11-07: `log_softmax` (shift by max inside and outside the log), `ce_loss` finite at z = [0,0,0,0,−2000]; `softmax_jacobian` = diag(p) − ppᵀ matches `numeric_jacobian` (column fill, guarded by a non-symmetric A @ z test), J symmetric, J𝟙 = 𝟙ᵀJ = 0, Jᵀ(−y/p) = p − y; broken-minus run predicted and confirmed (`code/drills/02_softmax.py`) |
| NumPy / PyTorch fluency gate (4 items) | — | Item 1 done 2026-11-09: reshape vs transpose, strides, `.contiguous()`; `code/drills/fluency_01_strides.py` asserts split = view, merge after `att @ v` needs a copy. Items 2–4 open |
| Step 0 · architecture sketch from memory | — | |
| M1 · softmax + scaled dot-product attention (NumPy) | 1.5–3 | Done 2026-11-20 (~4.0 h): `softmax` over `axis=-1` for any ndim (11-18); `attention` (SDPA, √d_k scaling, causal mask via `np.where(triu(…, k=1), -inf, scores)`) matches `F.scaled_dot_product_attention` at atol 1e-6, no-mask + causal; multiply-mask stand-in seen failing on negative scores |
| M2 · multi-head attention vs `nn.MultiheadAttention` | 2–4 | Done 2026-11-30 (~3.3 h, 11-25 not recorded): `mha(x, W_in, b_in, W_out, b_out, n_heads, causal)` in torch layout (`x @ W.T`), split = reshape (B,T,H,d) → transpose(0,2,1,3), merge = the reverse; matches `nn.MultiheadAttention` at atol 1e-6, no-mask + causal. 4 predicted breaks seen failing (no `b_out`, causal ignored → causal test only, `W_in` without `.T` → ValueError, (B,T,d,H) interleave). Two-sentence explanation passed 2026-12-02 (3 hint rounds) → **M2 PASSED** |
| M3 · LayerNorm, MLP, pre-norm block | 1.5–3 | Done 2026-12-19 (≥2.7 h recorded; 12-04, 12-09, 12-13, 12-16 not recorded): `layernorm` (last axis, keepdims, biased ÷N, ε=1e-5 inside √) matches `nn.LayerNorm`; `mlp` (torch layout, GELU tanh) and pre-norm `block` (`x1 = x + mha(ln(x))`, `out = x1 + mlp(ln(x1))`) match a composed torch block at atol 1e-6, causal + no-mask, output shape = input shape. `ddof=1` break predicted and seen failing (layernorm + both block tests) → **M3 DONE** |
| M4 · backward pass + gradcheck | 6–12 | Moved after M7 (ADR-009, 2026-12-20): order M5→M6→M7→M4→M8→M9 |
| M5 · port to PyTorch + embeddings, LM head | 2–4 | In progress: Step 1 (paper) done 2026-12-28 (`milestones/m5/PLAN.md`); Step 2 done 2026-12-30: 5 tests in `tests/test_m5.py`, Step 3 (code) started 2026-12-31: `block.py` done 2027-01-01 (matches the NumPy M3 block), `model.py` next |
| M6 · train/eval loop, overfit one batch | 2–3 | |
| M7 · full run, val loss < 1.7 | 2–5 | |
| M8 · RoPE | 2–4 | |
| M9 · sampling + KV cache | 3–5 | |

The Step 0 sketch and all five math must-haves together are estimated at 4–7 h.

**Extensions (after M9, not in the estimate):**
- Gated DeltaNet (linear attention) in place of softmax attention: a fixed-size state per head, updated by the delta rule and a Mamba2-style decay gate. Compare it against the M9 KV cache. Source: [Raschka, LLMs from scratch, ch04 §08](https://sebastianraschka.com/llms-from-scratch/ch04/08_deltanet/).

## Layout

| Path | What |
|------|------|
| `drills/NN-topic-problems.md` | Practice problems. Try these before opening the answers |
| `drills/NN-topic-answers.md` | Verified answers, plus the wrong turns I took on the way |
| `code/drills/` | NumPy checks for the drills |
| `milestones/` | Code for M1–M9, one folder per milestone |
| `mistakes.md` | Every wrong answer, each with one line on *why my rule was wrong* |
| `clicks.md` | Explanations that made a concept land, plus prerequisites I found I was missing |

## Working rules

1. Do every problem on paper first, then check it in NumPy.
2. A wrong answer gets a line in `mistakes.md` saying why my rule was wrong, not just the fix.
3. Test with random inputs. All-ones inputs hide index bugs.
