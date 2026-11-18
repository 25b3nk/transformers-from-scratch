import numpy as np


def softmax(arr):
    arr = np.array(arr)
    max_val = np.max(arr, axis=-1)
    max_val = np.expand_dims(max_val, axis=-1)
    s = np.sum(np.exp(arr - max_val), axis=-1)
    s = np.expand_dims(s, axis=-1)
    return np.exp(arr - max_val) / s
