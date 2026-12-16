import numpy as np


def gelu(x):
    out = 0.5 * x * (1 + np.tanh( ((2. / np.pi) ** 0.5) * (x + 0.044715 * (x ** 3))))
    return out

def mlp(x, W1, b1, W2, b2):
    # l2(gelu(l1(torch.from_numpy(x))))
    out = x @ W1.T + b1
    out = gelu(out)
    out = out @ W2.T + b2
    return out
