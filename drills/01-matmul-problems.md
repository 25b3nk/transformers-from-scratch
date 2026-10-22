# Drill 01: batched matmul shapes

Do every problem on paper first, then check it in NumPy. Answers are in `01-matmul-answers.md`.

Rule: `(..., m, k) @ (..., k, n) → (..., m, n)`. The leading dims are batch dims. They must match or broadcast.

## Level 1: shapes only (give the output shape, or say it errors and why)

1. (3, 4) @ (4, 2)
2. (5, 3, 4) @ (5, 4, 2)
3. (5, 3, 4) @ (4, 2)
4. (5, 3, 4) @ (5, 2, 4)
5. (2, 5, 3, 4) @ (2, 5, 4, 7)
6. (2, 1, 3, 4) @ (5, 4, 7)
7. (2, 5, 3, 4) @ (2, 4, 7)

## Level 2: by hand with numbers

8. A (2, 2, 2): A[0] = [[1, 2], [3, 4]], A[1] = [[0, 1], [1, 0]]. B (2, 2, 2): B[0] = [[1, 0], [0, 1]], B[1] = [[2, 3], [4, 5]]. Compute A @ B. What did B[0] do, and what did A[1] do?
9. Same A, with W = [[1, 1], [0, 1]] of shape (2, 2). Compute A @ W. How many times was W used?

## Level 3: meaning

10. x (B, T, C) @ W (C, 3C): write it as an explicit loop. Which indices does the loop run over?
11. (B, H, T, d) @ (B, H, d, T): what does one entry `out[b, h, i, j]` mean in words?
12. x (B, T, C): what is the shape of `x @ x.transpose(0, 2, 1)`? What does NumPy's `x.T` do on a 3D array, and is `x @ x.T` valid?

## Check snippet

```python
import numpy as np
a = np.ones((2, 1, 3, 4)); b = np.ones((5, 4, 7))
try:
    print((a @ b).shape)
except ValueError as e:
    print("error:", e)
```

For #10, run the loop on **random** inputs and compare with `np.allclose`.
