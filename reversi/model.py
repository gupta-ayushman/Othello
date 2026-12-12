"""ReversiNet: a tiny encoder-only Reversi / Othello transformer (MLX).

Ported from Pawn:
64 square tokens -> pre-norm blocks (QK-norm attention + Geometric Attention
Bias, SwiGLU MLP) -> per-square policy head (64 logits) + value head.
"""

import json
from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from reversi.board import N_PIECE


@dataclass
class Config:
    dim: int = 96
    layers: int = 8
    heads: int = 4
    mlp_mult: float = 2.0
    gab: bool = True
    gab_pool: int = 4  # channels per square after average pooling
    gab_hidden: int = 32
    gab_templates: int = 16
    value_dim: int = 8


class GAB(nn.Module):
    """Board-conditioned attention bias: per-layer mixing weights over a shared template bank."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.compress = nn.Linear(64 * cfg.gab_pool, cfg.gab_hidden)
        self.norm1 = nn.LayerNorm(cfg.gab_hidden)
        self.mix = nn.Linear(cfg.gab_hidden, cfg.heads * cfg.gab_templates)
        self.norm2 = nn.LayerNorm(cfg.gab_templates)

    def __call__(self, x, templates):
        B = x.shape[0]
        c = self.cfg
        z = x.reshape(B, 64, c.gab_pool, -1).mean(-1).reshape(B, -1)
        z = self.norm1(nn.gelu(self.compress(z)))
        z = self.norm2(nn.gelu(self.mix(z)).reshape(B, c.heads, c.gab_templates))
        return templates(z).reshape(B, c.heads, 64, 64).astype(x.dtype)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        d, h = cfg.dim, cfg.heads
        self.h = h
        self.n1 = nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = nn.RMSNorm(d // h)
        self.kn = nn.RMSNorm(d // h)
        self.proj = nn.Linear(d, d, bias=False)
        self.gab = GAB(cfg) if cfg.gab else None
        self.n2 = nn.RMSNorm(d)
        hid = int(cfg.mlp_mult * d)
        self.up = nn.Linear(d, 2 * hid, bias=False)
        self.down = nn.Linear(hid, d, bias=False)
        self.proj.weight = mx.zeros_like(self.proj.weight)
        self.down.weight = mx.zeros_like(self.down.weight)

    def __call__(self, x, templates):
        B, T, D = x.shape
        y = self.n1(x)
        qkv = self.qkv(y).reshape(B, T, 3, self.h, D // self.h).transpose(2, 0, 3, 1, 4)
        q, k, v = self.qn(qkv[0]), self.kn(qkv[1]), qkv[2]
        bias = self.gab(y, templates) if self.gab is not None else None
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=(D // self.h) ** -0.5, mask=bias)
        x = x + self.proj(a.transpose(0, 2, 1, 3).reshape(B, T, D))
        g, u = mx.split(self.up(self.n2(x)), 2, axis=-1)
        return x + self.down(nn.silu(g) * u)


class ReversiNet(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.piece = nn.Embedding(N_PIECE, d)
        self.square = mx.random.normal((64, d)) * 0.02
        if cfg.gab:
            self.templates = nn.Linear(cfg.gab_templates, 64 * 64)
            self.templates.weight = mx.random.normal(self.templates.weight.shape) * 0.02
            self.templates.bias = mx.zeros_like(self.templates.bias)
        else:
            self.templates = None
        self.blocks = [Block(cfg) for _ in range(cfg.layers)]
        self.norm = nn.RMSNorm(d)
        self.pol = nn.Linear(d, 1)
        self.qhead = nn.Linear(d, 1)
        self.v1 = nn.Linear(d, cfg.value_dim)
        self.v2 = nn.Linear(64 * cfg.value_dim, 64)
        self.v3 = nn.Linear(64, 1)

    def __call__(self, boards, return_q: bool = False):
        """boards: (B, 64) int -> policy logits (B, 64), value logit (B,) [, q logits (B, 64)]"""
        x = self.piece(boards) + self.square
        x = x.astype(self.blocks[0].qkv.weight.dtype)
        for b in self.blocks:
            x = b(x, self.templates)
        # Keep heads in float32 (just like Pawn) so large policy logits retain full precision.
        x = self.norm(x.astype(self.pol.weight.dtype))
        pol = self.pol(x).squeeze(-1)
        B = x.shape[0]
        v = nn.gelu(self.v2(nn.gelu(self.v1(x)).reshape(B, -1)))
        v = self.v3(v).squeeze(-1)
        if return_q:
            q = self.qhead(x).squeeze(-1)
            return pol, v, q
        return pol, v


def count_params(m: nn.Module) -> int:
    return sum(v.size for _, v in tree_flatten(m.parameters()))


def save(m: ReversiNet, path: str):
    m.save_weights(path + ".safetensors")
    with open(path + ".json", "w") as f:
        json.dump(asdict(m.cfg), f)


def load(path: str) -> ReversiNet:
    with open(path + ".json") as f:
        m = ReversiNet(Config(**json.load(f)))
    m.load_weights(path + ".safetensors", strict=False)
    m.eval()
    return m
