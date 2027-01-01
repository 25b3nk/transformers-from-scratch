import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.C = C
        self.l1 = nn.Linear(C, 4*C)
        self.l2 = nn.Linear(4*C, C)
        self.gelu = nn.GELU(approximate='tanh')

    def forward(self, x):
        out = self.l2(self.gelu(self.l1(x)))  # B, T, C
        assert out.shape == x.shape
        return out


class MHA(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.C = C
        self.H = H
        assert C % H == 0
        self.in_proj = nn.Linear(C, 3*C)
        self.out_proj = nn.Linear(C, C)

    def forward(self, x):
        H = self.H
        B, T, C = x.shape
        d = C // H
        in_proj = self.in_proj(x)  # B T 3C
        q = in_proj[:, :, :C].reshape(B, T, H, d).transpose(2, 1)      # B H T d
        k = in_proj[:, :, C:2*C].reshape(B, T, H, d).transpose(2, 1)   # B H T d
        v = in_proj[:, :, 2*C:3*C].reshape(B, T, H, d).transpose(2, 1) # B H T d
        scores = q @ k.transpose(2, 3)     # B H T T
        scores = scores * (1. / d ** 0.5)  # B H T T
        mask = torch.triu(torch.ones(scores.shape, dtype=torch.bool), diagonal=1)  # B H T T
        attn = torch.softmax(scores.masked_fill(mask, -torch.inf), dim=-1) @ v  # B H T T @ B H T d = B H T d
        attn_output = attn.transpose(1, 2).reshape(B, T, C)  # B T C
        out_proj = self.out_proj(attn_output)  # B T C
        assert x.shape == out_proj.shape
        return out_proj


class Block(nn.Module):
    def __init__(self, C, H):
        super().__init__()
        self.C = C
        self.H = H
        self.ln1 = nn.LayerNorm(C)
        self.ln2 = nn.LayerNorm(C)
        self.mlp = MLP(C)
        self.mha = MHA(C, H)

    def forward(self, x):
        x1 = x + self.mha(self.ln1(x))     # B T C
        out = x1 + self.mlp(self.ln2(x1))  # B T C
        assert out.shape == x.shape
        return out
