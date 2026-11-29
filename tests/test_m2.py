import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import MultiheadAttention

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))


B = 2
T = 7
C= 12
H = 4

rng = np.random.default_rng(seed=42)
x = rng.standard_normal((B,T,C))
W_in = rng.standard_normal((3*C, C))
b_in = rng.standard_normal((3*C,))
W_out = rng.standard_normal((C, C))
b_out = rng.standard_normal((C,))
n_heads = H


def test_mha():
    _test_mha()


def _test_mha(causal=False):
    from milestones.m2.mha import mha
    out = mha(x, W_in, b_in, W_out, b_out, n_heads, causal)
    m = MultiheadAttention(C, H, batch_first=True, dtype=torch.float64)
    torch_out = None
    with torch.no_grad():
        m.in_proj_weight.copy_(torch.from_numpy(W_in))
        m.in_proj_bias.copy_(torch.from_numpy(b_in))
        m.out_proj.weight.copy_(torch.from_numpy(W_out))
        m.out_proj.bias.copy_(torch.from_numpy(b_out))
        x_torch = torch.from_numpy(x)
        if causal:
            mask = torch.from_numpy(np.triu(np.ones((T, T), dtype=bool), k=1))
            torch_out, _ = m(x_torch, x_torch, x_torch, need_weights=False, attn_mask=mask, is_causal=True)
        else:
            torch_out, _ = m(x_torch, x_torch, x_torch, need_weights=False)
    assert np.allclose(out, torch_out, atol=1e-6, rtol=0)


def test_mha_causal():
    _test_mha(causal=True)

