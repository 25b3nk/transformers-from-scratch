import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.C = C
        self.l1 = nn.Linear(C, 4*C)
        self.l2 = nn.Linear(4*C, C)
        self.gelu = nn.GELU(approximate='tanh')


class MHA(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.C = C
        self.H = H
        self.in_proj = nn.Linear(C, 3*C)
        self.out_proj = nn.Linear(C, C)


class Block(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.C = C
        self.H = H
        self.ln1 = nn.LayerNorm(C)
        self.ln2 = nn.LayerNorm(C)
        self.mlp = MLP(C)
        self.mha = MHA(C, H)
