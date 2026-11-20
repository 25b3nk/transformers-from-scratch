import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

root_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root_dir))


seed = 42
torch.manual_seed(seed)
rng = np.random.default_rng(seed)


shape = (8, 16, 12, 64)
q = rng.standard_normal(shape)
k = rng.standard_normal(shape)
v = rng.standard_normal(shape)

def test_attention_no_mask():
    from milestones.m1.attention import attention
    query = torch.from_numpy(q)
    key = torch.from_numpy(k)
    value = torch.from_numpy(v)
    assert np.allclose(torch.from_numpy(attention(q, k, v, causal=False)), F.scaled_dot_product_attention(query, key, value), atol=1e-6, rtol=0)


def test_attention_causal():
    from milestones.m1.attention import attention
    query = torch.from_numpy(q)
    key = torch.from_numpy(k)
    value = torch.from_numpy(v)
    assert np.allclose(torch.from_numpy(attention(q, k, v, causal=True)), F.scaled_dot_product_attention(query, key, value, is_causal=True), atol=1e-6, rtol=0)


def _assert_softmax(input_arr):
    from milestones.m1.softmax import softmax
    assert np.all(np.isfinite(softmax(input_arr)))
    assert np.allclose(np.sum(softmax(input_arr), axis=-1), 1)


def test_softmax():
    from milestones.m1.softmax import softmax
    input_arr = [[1000, 1001]]
    _assert_softmax(input_arr)
    assert np.allclose(softmax(input_arr), softmax([[0, 1]]))
    assert np.allclose(np.array([1, np.e]) / (1 + np.e), softmax(input_arr))
    _assert_softmax([[1000, 1001], [0, 1]])
    _assert_softmax([[[1000, 1001], [0, 1]]])
    _assert_softmax(rng.random(shape))
