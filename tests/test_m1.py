import numpy as np
import torch
import torch.nn.functional as F

seed = 42
torch.manual_seed(seed)
rng = np.random.default_rng(seed)


shape = (8, 16, 12, 64)
q = rng.random(shape)
k = rng.random(shape)
v = rng.random(shape)

def test_attention_no_mask():
    import sys
    from pathlib import Path
    root_dir = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root_dir))
    from milestones.m1.attention import attention
    query = torch.from_numpy(q)
    key = torch.from_numpy(k)
    value = torch.from_numpy(v)
    assert np.allclose(torch.from_numpy(attention(q, k, v, causal=False)), F.scaled_dot_product_attention(query, key, value), atol=1e-6, rtol=0)
