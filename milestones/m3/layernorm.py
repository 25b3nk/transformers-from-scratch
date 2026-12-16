import numpy as np


def layernorm(x,      # B, T, C
              gamma,  # C
              beta,   # C
              eps=1e-5):
    mu = np.mean(x, axis=-1, keepdims=True)  # B, T, 1
    assert mu.shape == (x.shape[0], x.shape[1], 1)
    var = np.var(x, axis=-1, keepdims=True)  # B, T, 1
    assert var.shape == (x.shape[0], x.shape[1], 1)
    s = (var + eps) ** 0.5      # B, T, 1
    assert s.shape == (x.shape[0], x.shape[1], 1)
    x_cap = (x - mu) * 1. / s   # B, T, C
    assert x_cap.shape == x.shape
    out = x_cap * gamma + beta  # B, T, C
    assert out.shape == x.shape
    return out
