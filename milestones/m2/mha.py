import numpy as np

from ..m1.attention import attention


def _reshape(in_arr, shape):
    return np.reshape(in_arr, shape).transpose(0, 2, 1, 3)

def mha(x, W_in, b_in, W_out, b_out, n_heads, causal=False):
    B, T, C = x.shape
    out = x @ W_in.T + b_in
    H = n_heads
    d = C // H
    shape = (B, T, H, d)
    q = _reshape(out[:, :, :C], shape)
    k = _reshape(out[:, :, C:2*C], shape)
    v = _reshape(out[:, :, 2*C:3*C], shape)
    attn = attention(q, k, v, causal)
    attn_reshaped = np.reshape(attn.transpose(0, 2, 1, 3), (B,T,C))
    return attn_reshaped @ W_out.T  + b_out
