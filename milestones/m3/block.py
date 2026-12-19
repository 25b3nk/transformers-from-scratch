from ..m2.mha import mha
from .layernorm import layernorm
from .mlp import mlp


def block(x,       # B, T, C
          W_in,    # 3C, C
          b_in,    # 3C
          W_out,   # C, C
          b_out,   # C
          W1,      # 4C, C
          b1,      # 4C
          W2,      # C, 4C
          b2,      # C
          gamma,   # C
          beta,    # C
          gamma2,  # C
          beta2,   # C
          n_heads, # H
          causal=False):
    x1 = x + mha(layernorm(x, gamma, beta), W_in, b_in, W_out, b_out, n_heads, causal)  # B, T, C
    assert x1.shape == x.shape
    out = x1 + mlp(layernorm(x1, gamma2, beta2), W1, b1, W2, b2)  # B, T, C
    assert out.shape == x.shape
    return out
