# Drill 01: answers

All answers were checked in NumPy on 2026-10-22. The full rule:

1. Line the shapes up **from the right**.
2. Each leading dim is either carried through (equal in both) or broadcast (one is 1 or missing). Anything else is an error.
3. Do a 2D matmul on the last two dims.

## Level 1

| # | Problem | Answer | Why |
|---|---------|--------|-----|
| 1 | (3,4) @ (4,2) | (3, 2) | Plain 2D |
| 2 | (5,3,4) @ (5,4,2) | (5, 3, 2) | Batch 5 carried through |
| 3 | (5,3,4) @ (4,2) | (5, 3, 2) | The missing batch dim broadcasts, so the same matrix is used 5 times |
| 4 | (5,3,4) @ (5,2,4) | error | Inner dims 4 vs 2 |
| 5 | (2,5,3,4) @ (2,5,4,7) | (2, 5, 3, 7) | Both batch dims carried through |
| 6 | (2,1,3,4) @ (5,4,7) | (2, 5, 3, 7) | Right-aligned: (2,1) vs (·,5). The 1 stretches to 5 and the missing dim takes 2 |
| 7 | (2,5,3,4) @ (2,4,7) | error | Right-aligned: 5 vs 2, and neither is 1. It does **not** line up from the left |

## Level 2

**8.** A @ B = [[[1, 2], [3, 4]], [[4, 5], [2, 3]]].
- B[0] is the identity, so A[0] passes through unchanged.
- A[1] is a permutation matrix on the left, so it swaps the rows of B[1].

**9.** A @ W = [[[1, 3], [3, 7]], [[0, 1], [1, 1]]]. W is used twice, once per batch slice, because it broadcasts across the batch.

## Level 3

**10.** The explicit loop:

```python
for b in range(B):
    for t in range(T):
        for n in range(3 * C):
            out[b, t, n] = sum(x[b, t, k] * W[k, n] for k in range(C))
```

- `b` and `t` are looped over, but W doesn't depend on them. The same W is applied to all B·T token vectors independently.
- `n` runs over the output features.
- `k` is the contracted index, the one that gets summed.

This is the same as `(x.reshape(B*T, C) @ W).reshape(B, T, 3*C)`. See `code/drills/01_matmul_loop.py`.

**11.** `out[b, h, i, j]` is the raw attention score of query position i against key position j, in sequence b and head h. It equals q_i · k_j, taken **before** the 1/√d scaling and the softmax. It's a score for a *pair* of positions, not a "value" (V is a separate tensor that isn't part of this matmul).

**12.**
- `x @ x.transpose(0, 2, 1)` is (B, T, T): a T×T score matrix per sequence.
- `x.T` reverses **all** axes: (B, T, C) → (C, T, B). On 2D arrays this only looks like a swap.
- `x @ x.T` is valid only when T == C (inner dims) **and** B and C broadcast (equal, or one of them is 1). Examples: (1,3,3) gives (3,3,1), and (5,1,1) gives (5,1,5).
- Even when it runs, it does **not** compute the per-sequence product, so you get a wrong answer with no error. Use `transpose(0, 2, 1)`, `swapaxes(-1, -2)` or `.mT`.
