import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import LayerNorm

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

def test_layernorm():
    from milestones.m3.layernorm import layernorm
    t_layernorm = LayerNorm(C, dtype=torch.float64)
    with torch.no_grad():
        t_layernorm.weight.copy_(torch.from_numpy(gamma))
        t_layernorm.bias.copy_(torch.from_numpy(beta))
        assert np.allclose(t_layernorm(torch.from_numpy(x)), layernorm(x, gamma, beta), atol=1e-6, rtol=0)
