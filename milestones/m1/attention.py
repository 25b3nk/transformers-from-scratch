import math

import numpy as np

from .softmax import softmax


def attention(q, k, v, causal=False):
    d_k = q.shape[-1]
    int_out = (q @ k.transpose(0, 1, 3, 2)) / math.sqrt(d_k)
    if causal:
        mask = np.triu(np.full(int_out.shape[-2:], True), k=1)
        int_out = np.where(mask, -np.inf, int_out)
    s_out = softmax(int_out)
    out = s_out @ v
    return out
