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
