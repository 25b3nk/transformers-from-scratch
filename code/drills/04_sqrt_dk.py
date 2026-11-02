import numpy as np

N = 100_000


def softmax(z):
    output = np.zeros(len(z))
    for i in range(len(z)):
        output[i] = np.exp(z[i] - z.max())
    output = output / output.sum()
    return output


def cal_qk(N, d):
    q = np.random.randn(N, d)
    k = np.random.randn(N, d)

    out = np.sum((q * k), axis=-1)
    var = np.var(out)
    assert np.isclose(var, d, rtol=0.016)

    out2 = out * 1. / d ** 0.5
    print(max(softmax(out[:8])), max(softmax(out2[:8])))
    assert np.isclose(np.var(out2), 1, rtol=0.016)


for d in [16, 64, 256]:
    cal_qk(N, d)

for i in range(8):
    cal_qk(N, 512)
