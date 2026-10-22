# Mistakes log

Format: date · item · what I said → *why my rule was wrong*. Newest first.

## Math must-have 1: matmul shapes

- 2026-10-22 · drill #12 · Said `x @ x.T` is valid "if B == T == C" → *I took a sufficient condition for the exact one.* Exact: T == C and B, C broadcast. Bigger lesson: even when it runs, the result is wrong.
- 2026-10-22 · drill #10 · Tested the loop with all-ones inputs → *I treated "allclose is True" as proof, but with all-ones inputs every entry = C, so wrong indexing passes too.* Always test with random inputs.
- 2026-10-21 · drill #12 · Gave (B, C, T) for `x @ x.transpose(0, 2, 1)` → *I gave the shape of the transposed operand instead of the product.* Answer: (B, T, T). Also, NumPy `.T` reverses **all** axes.
- 2026-10-21 · drill #11 · Said `out[b,h,i,j]` = "value for that token" → *I thought of the output as per-token, but the two free indices i, j make it a pair score.* "Value" is V, a separate tensor.
- 2026-10-21 · drill #7 · Said (2,5,3,4) @ (2,4,7) → (2,5,3,7), thinking the 5 broadcasts → *I lined batch dims up from the left; they line up from the right.* 5 vs 2, neither is 1, so it's an error.
- 2026-10-20 · einsum · Called b, h "broadcast" in `bhid,bhjd->bhij` → *I mixed up "carried through" (matched in both inputs and the output) with broadcasting (stretching a size-1 or missing dim).*
- 2026-10-20 · einsum · Wrote `bhtd,bhtd->bhtt` → *I thought einsum letters name sizes; they name axes.* The query position and key position are different axes (i, j) even though both have size T.
