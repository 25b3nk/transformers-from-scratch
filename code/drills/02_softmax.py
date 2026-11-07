'''
Numerical check = test your paper formula against a brute-force estimate of the same derivative that uses no calculus.

No, NumPy does not do the derivation. You already did that on paper. NumPy does two independent computations, and you compare them.

1. Analytic gradient: plug your derived formula into code: softmax(z) - y.
2. Numeric gradient: estimate the slope from the definition of a derivative. Nudge one logit up and down by a tiny ε and see how the loss changes:
   (L(z + ε·e_j) - L(z - ε·e_j)) / (2ε)
   Here e_j is the vector with 1 at position j and 0 elsewhere. Repeat for every j.

Both are plain NumPy: np.exp, np.log, np.sum, and a loop over j. No autodiff.

If the two vectors match (max difference ~1e-10), your formula is right. If not, the derivation or the code has a bug. This is called a gradient check, and it's the standard way to verify manual backward passes, which you'll need for M-later milestones (attention, LayerNorm).
'''

import numpy as np

np.random.seed(0)

D = 5
t = 3
z = np.random.randn(D)

y = np.zeros(D)
y[t] = 1

def softmax(z):
    output = np.zeros(len(z))
    for i in range(len(z)):
        output[i] = np.exp(z[i] - z.max())
    output = output / output.sum()
    return output


def log_softmax(z, log_base_10=False):
    out = z - z.max() - np.log(np.sum(np.exp(z - z.max())))
    if log_base_10:
        return out / np.log(10)
    return out


def ce_loss(z, y, log_base_10=False):
    lp = log_softmax(z, log_base_10)
    return -np.sum(y * lp)


def ce_loss_old(z, y, log_base_10=False):
    p = softmax(z)
    if log_base_10:
        return -np.sum(y * np.log10(p))
    else:
        return -np.sum(y * np.log(p))

def ce_grad_analytic(z, y, log_base_10=False):
    p = softmax(z)
    output = p - y
    if log_base_10:
        return output * 1. / np.log(10)
    else:
        return output

def numeric_grad(f, z, eps=1e-5):
    g = np.zeros_like(z)
    for j in range(len(z)):
        z_plus = np.copy(z)
        z_plus[j] += eps
        z_minus = np.copy(z)
        z_minus[j] -= eps
        g[j] = (f(z_plus) - f(z_minus)) / (2*eps)
    return g

# Test softmax
assert np.allclose(softmax(np.zeros(D)), np.ones(D)*(1./D))
assert np.allclose(softmax(z), softmax(z+100))
assert np.all(np.isfinite(softmax(np.array([1000., 1001., 1002., 1003.]))))
assert np.isclose(np.sum(softmax(np.array([1000., 1001., 1002., 1003.]))), 1)

assert np.isclose(np.sum(softmax(np.array([0, 0, 0, 0, -2000]))), 1)

# Test log softmax
z1 = np.array([1000., 1001., 1002., 1003., 1004.])
z2 = np.array([0., 1., 2., 3., 4.])
assert np.allclose(log_softmax(z1), log_softmax(z2))

# Test ce_loss
assert np.isclose(ce_loss(np.zeros(D), y), np.log(D))
z_bad = np.array([0., 0., 0., 0., -2000])
assert np.isfinite(ce_loss(z_bad, y))
assert np.isclose(ce_loss(z_bad, y), np.log(4))

# Test analytic gradient and numeric gradient
# For natural log
diff = np.max(np.abs(ce_grad_analytic(z,y) - numeric_grad(lambda z: ce_loss(z, y), z)))
# print(diff)
assert diff < 1e-8

# for log to base 10
diff = np.max(np.abs(ce_grad_analytic(z,y, log_base_10=True) - numeric_grad(lambda z: ce_loss(z, y, log_base_10=True), z)))
# print(diff)
assert diff < 1e-8


def softmax_jacobian(z):
    p = softmax(z)
    J = np.diag(p) - np.outer(p, p)
    return J

def numeric_jacobian(f, z, h = 1e-5):
    check = f(z)
    z = z.astype(float)
    J = np.zeros((check.shape[0], z.shape[0]))  
    for j in range(z.shape[0]):
        z_plus = z.copy()
        z_plus[j] += h
        z_minus = z.copy()
        z_minus[j] -= h
        J[:, j] = (f(z_plus) - f(z_minus)) / (2. * h)
    return J

# Test numeric jacobian
A = np.random.randn(3, 5)
assert np.allclose(numeric_jacobian(lambda v: A @ v, z), A)

# z = np.array([1,2,3,4,5])
assert np.allclose(softmax_jacobian(z), numeric_jacobian(softmax, z))

J = softmax_jacobian(z)
ones = np.ones(J.shape[1])
assert np.allclose( J @ ones, 0)
assert np.allclose( ones @ J, 0)
assert np.allclose(J, J.T)

# Test chain rule
assert np.allclose(J.T @ (-y / softmax(z)) , ce_grad_analytic(z, y))
