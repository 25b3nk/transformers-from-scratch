import numpy as np


def numerical_jacobian(f, x, h = 1e-5):
    check = f(x)
    x = x.astype(float)
    J = np.zeros((check.shape[0], x.shape[0]))
    for j in range(x.shape[0]):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[j] += h*1.
        x_minus[j] -= h*1.
        out = (f(x_plus) - f(x_minus)) / (2. * h)
        J[:, j] = out
    return J


# 2
f = lambda x: x ** 2
# x = np.array([1,-2,3])
x = np.random.randn(3)
an_jacobian = lambda x: np.array([[2*x[0], 0,0], [0, 2*x[1],0], [0,0, 2*x[2]]])
assert np.allclose(numerical_jacobian(f, x), an_jacobian(x))

# 3
f = lambda x: np.array((x[0]*x[1], x[1]+x[2], x[0]**2))
# x = np.array([1,2,3])
x = np.random.randn(3)
an_jacobian = lambda x: np.array([[x[1],x[0], 0], [0, 1,1], [2*x[0], 0,0]])
assert np.allclose(numerical_jacobian(f, x), an_jacobian(x))


# 4
f = lambda x: x - np.mean(x)
# x = np.array([1,6,3])
x = np.random.randn(3)
an_jacobian = lambda x: np.eye(3) - np.ones((3, 3)) / 3
assert np.allclose(numerical_jacobian(f, x), an_jacobian(x))

# 9
def f(x):
    A = np.array([[1, 2, 0], [0, -1, 3]], dtype=float)
    h = A @ x
    y = h ** 2
    return y
# x = np.array([1,1,1])
x = np.random.randn(3)
an_jacobian = lambda x: np.array([[2*(x[0] + 2*x[1]), 4*(x[0] + 2*x[1]), 0],
                                  [0, -2*(-x[1] + 3*x[2]), 6*(-x[1] + 3*x[2])]])
assert np.allclose(numerical_jacobian(f, x), an_jacobian(x))

eps = 1e-10

def layernorm(x):
    mu = np.mean(x)
    var = np.var(x)
    s = (var + eps) ** 0.5
    x_cap = (x - mu) * 1. / s
    return x_cap

x = np.random.randn(5,)
y = layernorm(x)
assert np.isclose(np.mean(y), 0)
assert np.isclose(np.var(y), 1)

def layernorm_jacobian(x):
    N = x.shape[0]
    J = np.zeros((N, N))
    x_cap = layernorm(x)
    s = np.var(x)
    for i in range(N):
        for j in range(N):
            delta = 0
            if i == j:
                delta = 1
            J[i,j] = (1. / (N*((s + eps) ** 0.5))) * (N*delta - 1 - x_cap[i]*x_cap[j])
    return J

def layernorm_backward(x, g):
    # ∂L/∂x = (−1/s)[(g·x̂)x̂/N + mean(g)𝟙 − g]
    var = np.var(x)
    s = (var + eps) ** 0.5
    N = x.shape[0]
    x_cap = layernorm(x)
    mean_g = np.mean(g) * np.ones(g.shape)
    return (-1/s) * ( np.sum(g * x_cap) * x_cap * 1. / N + mean_g - g )

x = np.random.randn(5,)
g = np.random.randn(5,)

J1 = numerical_jacobian(layernorm, x)
J2 = layernorm_jacobian(x)
assert np.allclose(J1, J2)
assert np.allclose(J2, J2.transpose())

grad1 = J2.transpose() @ g
grad2 = layernorm_backward(x, g)
assert np.allclose(grad1, grad2)
assert np.isclose(0, np.sum(grad2))
