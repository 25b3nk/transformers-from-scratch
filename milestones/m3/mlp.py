import numpy as np


def gelu(x):
    out = 0.5 * x * (1 + np.tanh( ((2. / np.pi) ** 0.5) * (x + 0.044715 * (x ** 3))))
    return out

def mlp(x,  # B, T, C
        W1, # 4C, C
        b1, # 4C
        W2, # C, 4C
        b2  # C
        ):
    out = x @ W1.T + b1    # B, T, 4C
    assert out.shape == (x.shape[0], x.shape[1], W1.shape[0])
    out = gelu(out)        # B, T, 4C
    assert out.shape == (x.shape[0], x.shape[1], W1.shape[0])
    out = out @ W2.T + b2  # B, T, C
    assert out.shape == x.shape
    return out
