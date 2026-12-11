import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import GELU, LayerNorm, Linear

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))


B = 2
T = 7
C= 12
H = 4

rng = np.random.default_rng(seed=42)
x = rng.standard_normal((B,T,C))
gamma = rng.standard_normal(C)
beta = rng.standard_normal(C)
gamma2 = rng.standard_normal(C)
beta2 = rng.standard_normal(C)
W1 = rng.standard_normal((4*C, C))
b1 = rng.standard_normal(4*C)
W2 = rng.standard_normal((C, 4*C))
b2 = rng.standard_normal(C)


def test_layernorm():
    from milestones.m3.layernorm import layernorm
    t_layernorm = LayerNorm(C, dtype=torch.float64)
    with torch.no_grad():
        t_layernorm.weight.copy_(torch.from_numpy(gamma))
        t_layernorm.bias.copy_(torch.from_numpy(beta))
        assert np.allclose(t_layernorm(torch.from_numpy(x)), layernorm(x, gamma, beta), atol=1e-6, rtol=0)


def test_mlp():
    from milestones.m3.mlp import mlp
    l1 = Linear(C, 4*C, dtype=torch.float64)
    l2 = Linear(4*C, C, dtype=torch.float64)
    gelu = GELU(approximate="tanh")
    with torch.no_grad():
        l1.weight.copy_(torch.from_numpy(W1))
        l1.bias.copy_(torch.from_numpy(b1))
        l2.weight.copy_(torch.from_numpy(W2))
        l2.bias.copy_(torch.from_numpy(b2))
        assert np.allclose(mlp(x, W1, b1, W2, b2), l2(gelu(l1(torch.from_numpy(x)))), atol=1e-6, rtol=0)


def _torch_block(causal):
    # out = x1 + l2(gelu(l1(ln2(x1)))); x1 = x + attn(ln1(x))
    ln1 = LayerNorm(C, dtype=torch.float64)
    ln2 = LayerNorm(C, dtype=torch.float64)
    l1 = Linear(C, 4*C, dtype=torch.float64)
    l2 = Linear(4*C, C, dtype=torch.float64)
    gelu = GELU(approximate="tanh")
    with torch.no_grad():
        ln1.weight.copy_(torch.from_numpy(gamma))
        ln1.bias.copy_(torch.from_numpy(beta))
        ln2.weight.copy_(torch.from_numpy(gamma2))
        ln2.bias.copy_(torch.from_numpy(beta2))
        l1.weight.copy_(torch.from_numpy(W1.T))
        l1.bias.copy_(torch.from_numpy(b1))
        l2.weight.copy_(torch.from_numpy(W2.T))
        l2.bias.copy_(torch.from_numpy(b2))
        x1 =


def test_block_causal():
    from milestones.m3.block import block
    # block(x, W_in, b_in, W_out, b_out, W1, b1, W2, b2, g1, be1, g2, be2, n_heads, causal=False)
    
