import numpy as np

B = 2
T = 3
C = 4

def create_array(dims, val=0):
    output = []
    if len(dims) == 0:
        return []
    #print(dims, dims[1:])
    d = dims[0]
    if len(dims) == 1:
        #print(d)
        return [val]*d
    for i in range(d):
        output.append(create_array(dims[1:]))
    return output

x = np.random.rand(B,T,C) #create_array([B, T, C], val=1)
W = np.random.rand(C,3*C) #create_array([C, 3*C], val=1)

def matmul(a, b):
    # assuming a is of shape B, T, C and b is of shape C, 3C
    output = create_array([B, T, 3*C], val=1)
    for i in range(B):
        for j in range(T):
            for k in range(3*C):
                output[i][j][k] = 0
                for l in range(C):
                    output[i][j][k] += a[i][j][l]*b[l][k]
    return output

out = matmul(x, W)

print(out)

_ = np.allclose(out, x @ W)
print(_)



