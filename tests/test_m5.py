import sys
from pathlib import Path

import math
import numpy as np
import torch

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))


B = 2
T = 7
C = 12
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
W_in = rng.standard_normal((3*C, C))
b_in = rng.standard_normal((3*C,))
W_out = rng.standard_normal((C, C))
b_out = rng.standard_normal((C,))
n_heads = H
L = 4  # Number of transformer blocks in the main model
max_T = 128  # Max context/tokens allowed
V = 65  # Vocabulary size


def test_block():
    from milestones.m3.block import block
    from milestones.m5.block import Block
    out = block(x, W_in, b_in, W_out, b_out, W1, b1, W2, b2, gamma, beta, gamma2, beta2, n_heads, causal=True)
    t_block = Block(C, H).double()
    t_out = None
    with torch.no_grad():
        t_block.ln1.weight.copy_(torch.from_numpy(gamma))
        t_block.ln1.bias.copy_(torch.from_numpy(beta))
        t_block.ln2.weight.copy_(torch.from_numpy(gamma2))
        t_block.ln2.bias.copy_(torch.from_numpy(beta2))
        t_block.mlp.l1.weight.copy_(torch.from_numpy(W1))
        t_block.mlp.l1.bias.copy_(torch.from_numpy(b1))
        t_block.mlp.l2.weight.copy_(torch.from_numpy(W2))
        t_block.mlp.l2.bias.copy_(torch.from_numpy(b2))
        t_block.mha.in_proj.weight.copy_(torch.from_numpy(W_in))
        t_block.mha.in_proj.bias.copy_(torch.from_numpy(b_in))
        t_block.mha.out_proj.weight.copy_(torch.from_numpy(W_out))
        t_block.mha.out_proj.bias.copy_(torch.from_numpy(b_out))
        t_out = t_block(torch.from_numpy(x))
    assert t_out.shape == out.shape
    assert np.allclose(out, t_out, atol=1e-6, rtol=0)


def _get_model():
    from milestones.m5.model import GPT
    torch.manual_seed(42)
    model = GPT(V=65, C=128, n_heads=4, L=4, max_T=128)
    return model


def test_param_count():
    model = _get_model()
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert param_count == 801664


def test_init_loss():
    model = _get_model()
    idx = torch.randint(0, V, (8, 128))
    target = torch.randint(0, V, (8, 128))
    _, loss = model(idx, target)
    assert abs(loss - math.log(65)) < 0.05


def test_posit_emb():
    model = _get_model()
    idx = torch.tensor([[5, 5, 5, 5, 5, 5]])
    logits, _ = model(idx)
    assert not (torch.allclose(logits[0, 0], logits[0, 5], atol=1e-4))


def test_causal_mask():
    model = _get_model()
    idx1 = torch.tensor([[5, 6, 7, 8, 9]])
    idx2 = torch.tensor([[5, 6, 7, 8, 10]])
    logits1, _ = model(idx1)
    logits2, _ = model(idx2)
    assert torch.allclose(logits1[:, :-1], logits2[:, :-1], atol=1e-6)
    assert not torch.allclose(logits1[:, -1], logits2[:, -1], atol=1e-6)
