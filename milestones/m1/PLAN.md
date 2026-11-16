# M1 · Stable softmax + scaled dot-product attention (NumPy)

Planned 2026-11-10, starting 2026-11-11. Estimate 1.5–3 h. Target: passes in one evening.

## Problem statement

Write a stable softmax and scaled dot-product attention in NumPy, with an optional causal mask.

    attention(Q, K, V) = softmax(Q·Kᵀ / √d_k) · V

With the causal mask, position i cannot attend to any position j > i.

## Acceptance test (from the spec)

1. The output matches `F.scaled_dot_product_attention` to **1e-6**, both with and without the causal mask.
2. `softmax([1000, 1001])` gives **no NaN**.

## Deliverables

| File | What |
|------|------|
| `tests/test_m1.py` | Written **first**, before the code. Torch is used only as the reference here |
| `milestones/m1/attention.py` | `softmax(x, axis=-1)` and `attention(q, k, v, causal=False)`, NumPy only |
| Shape asserts | Every function asserts its input and output shapes. Every tensor line gets a shape comment |

## Step 1: paper first (~10 min, before any code)

For `q, k, v` of shape `(B, H, T, d)`:

- [x] Write the shape at each step: scores → scaled → masked → softmax weights → output.
- [x] Which axis does the softmax run over, and why that one?
- [x] Masked positions get 0 or −inf? Explain why.
- [x] Does the mask go before or after the scaling? Before or after the softmax?
- [x] `softmax` in `code/drills/02_softmax.py` is 1-D and uses a loop. What changes so it works on a 4-D array along the last axis? (Hint: what does `z.max()` reduce over?)
- [x] Prediction: what does a row of the causal weight matrix look like for position 0? For position T−1?

Send the predictions for a check before running anything.

## Step 2: setup

- [x] Create `tests/` and install `pytest` in the existing `.venv`
- [x] Fix the seeds (NumPy and torch)

## Step 3: write the test

- [x] Use random q/k/v, not all-ones (all-ones hides index bugs)
- [x] Use different values for T and d so that a swapped axis fails loudly
- [ ] Case without the causal mask (done 11-16), and case with it, checked against the torch reference
- [ ] The `[1000, 1001]` NaN check
- [x] Watch the dtype: torch defaults to float32, and 1e-6 is a tight tolerance
- [x] Run the test and watch it fail (there's no code yet) before writing any code

## Step 4: write the code

- [ ] `softmax` that is stable along an axis
- [ ] `attention` with an optional causal mask, plus the shape asserts
- [ ] Run until the test passes. Then break one thing on purpose (drop the √d_k, or flip the mask) and predict which assert fails

## Step 5: close the session

- [ ] Fill in the M1 "Actual" hours in the `_tracking` learning note, and add a session-log line
- [ ] Add an M1 row to the README progress table
- [ ] Tick M1 in the spec doc and add a Progress-log row
- [ ] Wrong answers go in `mistakes.md` (with *why the rule was wrong*), clicks go in `clicks.md`
- [ ] Commit

## Rules

- No AI-written code and no reference code. Claude only quizzes and reviews.
- 45-minute stuck rule: write down the exact question, re-derive it on paper, check the docs, and only then ask for a hint (not code).
- The Step 0 sketch is skipped for now (11-10 review: no new gates before M1). Step 1 covers the attention part of it.
