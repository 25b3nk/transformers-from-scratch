import numpy as np
import torch

x = np.random.randn(2,3,8)
print(x.strides)  # print is strides in terms of number of bytes, we need to divide it by 8 to get the count of values the stride jumps over

# Testing torch
tensor = torch.from_numpy(x)
t2 = tensor.view((2,3,2,4))
assert (tensor.stride() == (24,8,1))
assert(t2.stride() == (24,8,4,1))

t3 = t2.transpose(1, 2)
assert(t3.stride() == (24,4,8,1))
assert (t3.is_contiguous() == False)
assert (t2.data_ptr() == t3.data_ptr())

t4 = t3.transpose(1, 2)
assert (t4.stride() == (24,8,4,1))
assert (t4.is_contiguous() == True)
assert (t4.data_ptr() == t2.data_ptr())

t5 = t4.view(2,3,8)
assert (t5.shape == torch.Size([2,3,8]))

t6 = torch.from_numpy(np.random.randn(2,2,3,4))
t7 = t6.transpose(1,2)
assert t7.stride() == (24,4,12,1)
exc_present = False
try:
    _ = t7.view(2,3,8)
except RuntimeError:
    exc_present = True
assert exc_present

t8 = t7.reshape(2,3,8)
assert (t8.shape == torch.Size([2,3,8]))
t9 = t7.contiguous().view(2,3,8)
assert (t9.shape == torch.Size([2,3,8]))
assert torch.equal(t8, t9)


def verify_t8_t7(t8, t7):
    for i in range (2):
        for j in range(3):
            for k in range(2):
                for l in range(4):
                    if t7[i,j,k,l] != t8[i,j,k*4+l]:
                        return False
    return True

assert verify_t8_t7(t8, t7)
