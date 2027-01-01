# M5 · Block in PyTorch + embeddings, sinusoidal positions, LM head

Planned 2026-12-21. Order per ADR-009: M5 → M6 → M7 → M4 → M8 → M9.

## Problem statement

Port the M3 pre-norm block to PyTorch, then build the full model around it: token embedding, sinusoidal positions, L blocks, final LayerNorm and LM head, returning logits and the cross-entropy loss. Autograd is allowed from here on.

## Acceptance test (from the spec)

1. Loss at init ≈ ln(65) ≈ 4.17.
2. Parameter count matches your formula.

Target config: V ≈ 65, T = 128, C = 128, H = 4, L = 4, ~0.8M params.

## Step 1: paper first (before any code)

1. **Building blocks.** Which torch modules will the PyTorch block use for attention, LayerNorm and the MLP? Check your attention choice against what M8 (RoPE on q and k) and M9 (KV cache) will need.
2. **Port check.** How will a test show that the torch block computes the same thing as your NumPy M3 `block`? Which weights get copied where, and at what tolerance?
3. **Token embedding.** Input `idx` shape and dtype, the embedding weight shape, and the output shape.
4. **Sinusoidal positions.** Write PE[pos, 2i] and PE[pos, 2i+1]. Shape of the table. Is it a parameter or not, and how do you store it in an `nn.Module`? Where is it added, and does it count in the parameter total?
5. **After the last block.** Final LayerNorm and LM head: shapes in and out, weight shapes. Tied to the token embedding or not? Decide, and say what it changes.
6. **Parameter count.** Full-model formula in V, C, L (and T, if it enters). Evaluate it at V = 65, C = 128, L = 4, T = 128, and compare with the 2026-12-06 Q9 number (≈ 0.81M).
7. **Loss at init.** Why should it be ≈ ln(65)? What must be true of the logits at init for that to hold? What tolerance will the test use, and what init choice could break it?
8. **Loss plumbing.** Shapes going into `F.cross_entropy`: logits (B, T, V) and targets (B, T). What has to be reshaped, and why?
9. **Data for the test.** Does the init-loss test need tiny Shakespeare, or will random token ids do? Where does V = 65 come from?
10. **Test strength.** Name two bugs that pass both acceptance tests. What extra check catches each?

Send the predictions for a check before running anything.

**Progress:** Q1 done 2026-12-21: own attention module (nn.Linear projections), nn.LayerNorm, nn.Linear, nn.GELU. First said nn.MultiheadAttention; fixed after the M8/M9 check (it can't take RoPE on q, k or a KV cache). Q2 done 2026-12-21: same input through NumPy M3 `block` and the torch block, `allclose(atol=1e-6)`; copy g1/be1, g2/be2 → ln1/ln2, W1/b1, W2/b2 → MLP linears, W_in/b_in, W_out/b_out → own attention's in/out projections. First answer missed the attention weights and the tolerance. Q3 done 2026-12-21: `idx` (B, T) integer ids → `nn.Embedding` weight (V, C), one row per token id → (B, T, C). Asked what `idx` is and whether the embedding sits in the block (no, once at the input); weight shape after 1 nudge. Q4 done 2026-12-21 (taught first, didn't know sinusoidal PE): table (T, C), broadcasts over B; PE[pos, 2i] = sin(pos / 10000^(2i/C)), PE[pos, 2i+1] = cos(same), i = 0 … C/2 − 1 (column pairs); row 0 = 0, 1, 0, 1, …; fixed, added once to the token embedding; `register_buffer`, not in `.parameters()`, so 0 params. Said (T,) first; buffer + count after 1 nudge. Q5 done 2026-12-21: `ln_f` (B, T, C) → (B, T, C), γ, β (C,); `lm_head` weight (V, C), (B, T, C) → (B, T, V); **tied** to the token embedding, saves V·C = 8,320 params. Asked whether the LM head is a block (no, one `nn.Linear`); said LN is elementwise (wrong reason); said (V,) for the head output, (B, T, V) after 1 nudge. Q6 done 2026-12-28: per block 4C² + 4C (attention) + 8C² + 5C (MLP) + 2 × 2C (LNs) = 12C² + 13C; total VC + L(12C² + 13C) + 2C = **801,664** at V = 65, C = 128, L = 4 (T does not enter). The 2026-12-06 number (809,984 ≈ 0.81M) had a separate `lm_head`, + VC = 8,320. Asked what L is; needed a recap of the embedding table. Q7 done 2026-12-28: uniform p = 1/65 → −ln(1/65) = ln(65) ≈ 4.17; needs all logits (nearly) equal, not zero. Default `nn.Embedding` N(0, 1) with the tied head gives logit std √128 ≈ 11.3 → near one-hot softmax → loss well above 4.17. Fix: embedding init std = 0.02 (value given) → logit std ≈ 0.23 → loss ≈ 4.17 + σ²/2 ≈ 4.20; dividing by √128 alone leaves std 1, loss ≈ 4.6–4.7. Test tolerance: 0.05 (his pick), with a fixed seed and a full-size batch (B·T ≥ 512) to keep noise small. Q8 done 2026-12-28 (1 nudge, worked from B = 2, T = 3 → 6 predictions): logits (B, T, V) → (B·T, V), targets (B, T) → (B·T,); merging is safe because each position is a separate prediction and the loss is their mean. Q9 done 2026-12-28: random ids are enough, since an untrained model gives ≈ 1/65 to every character whatever the targets; V = 65 is the number of unique characters in tiny Shakespeare. Q10 done 2026-12-28 (nudge: look at the 0-param pieces; both check inputs were given): (a) positional embeddings missing → feed one repeated token, assert the logits differ across positions; (b) causal mask missing → change only the last token, assert the logits at all earlier positions stay the same. **Step 1 DONE 2026-12-28.**

## Step 2: write the tests (`tests/test_m5.py`)

**DONE 2026-12-30.** Five tests: port match against the NumPy M3 `block`, param count 801,664, init loss within 0.05 of ln(65), repeated token (positions), last token changed (causal mask). All fail on the missing modules.

Interface the tests fix:
- `milestones/m5/block.py`: `Block(C, n_heads)`, always causal, with `ln1`, `ln2`, `mha.in_proj` (one packed (3C, C) weight), `mha.out_proj`, `mlp.l1`, `mlp.l2`
- `milestones/m5/model.py`: `GPT(V, C, n_heads, L, max_T)`; `model(idx, targets=None)` returns `(logits, loss)`, loss `None` without targets

## Step 3: code

**In progress (started 2026-12-31).** `block.py` **done 2027-01-01**: `MLP`, `MHA` and `Block` forwards written, `test_block` passes (matches the NumPy M3 `block`, causal, atol 1e-6). 12 parameter tensors, 1,884 parameters at C = 12, which matches 12C² + 13C. The other four M5 tests fail only because `model.py` doesn't exist yet.

**Next:** `model.py`, starting with `GPT.__init__`: token embedding, sinusoidal position buffer, L blocks, `ln_f`, tied `lm_head`, init std 0.02.
