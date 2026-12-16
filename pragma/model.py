"""PRAGMA-style encoder, scaled for a laptop.

event tokens --(Event Encoder)--> one vector per event
event vectors + time --(History Encoder)--> one vector per event + a [USR] customer vector
Masked fields are predicted from (token output, contextualised event vector).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

MASK = 1

SIZES = {
    # name: d_model, heads, event layers, history layers
    "xs": dict(d=64, heads=2, n_evt=1, n_hist=2),     # smoke tests
    "s": dict(d=192, heads=3, n_evt=2, n_hist=4),     # ~PRAGMA-S, fits any M-series Mac
    "m": dict(d=320, heads=5, n_evt=3, n_hist=6),     # free Kaggle/Colab GPU
}


@dataclass
class Config:
    vocab_sizes: list
    d: int = 192
    heads: int = 3
    n_evt: int = 2
    n_hist: int = 4
    max_len: int = 256
    dropout: float = 0.1


def block(d, heads, n, dropout):
    layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="gelu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, n, enable_nested_tensor=False)


class Pragma(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d, nf = cfg.d, len(cfg.vocab_sizes)
        self.value_emb = nn.ModuleList([nn.Embedding(v, d, padding_idx=0) for v in cfg.vocab_sizes])
        self.key_emb = nn.Parameter(torch.randn(nf, d) * 0.02)
        self.evt_tok = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.usr_tok = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pos = nn.Embedding(cfg.max_len + 1, d)
        self.hour = nn.Embedding(24, d)
        self.dow = nn.Embedding(7, d)
        self.dom = nn.Embedding(31, d)
        self.dt_proj = nn.Sequential(nn.Linear(1, d), nn.GELU(), nn.Linear(d, d))
        self.event_enc = block(d, cfg.heads, cfg.n_evt, cfg.dropout)
        self.hist_enc = block(d, cfg.heads, cfg.n_hist, cfg.dropout)
        self.norm = nn.LayerNorm(d)
        self.pred = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.LayerNorm(d))
        self.out_bias = nn.ParameterList([nn.Parameter(torch.zeros(v)) for v in cfg.vocab_sizes])

    def forward(self, codes, logdt, cal, pad):
        """codes [B,L,F] long, logdt [B,L] float, cal [B,L,3] long, pad [B,L] bool (True = padding)."""
        B, L, nf = codes.shape
        d = self.cfg.d
        tok = torch.stack([self.value_emb[j](codes[..., j]) for j in range(nf)], dim=2) + self.key_emb  # B,L,F,d
        x = torch.cat([self.evt_tok.expand(B * L, 1, d), tok.reshape(B * L, nf, d)], dim=1)
        x = self.event_enc(x)
        tok_out = x[:, 1:].reshape(B, L, nf, d)
        evt = x[:, 0].reshape(B, L, d)

        pos = torch.arange(L, device=codes.device)
        evt = evt + self.pos(pos + 1) + self.dt_proj(logdt.unsqueeze(-1)) \
            + self.hour(cal[..., 0]) + self.dow(cal[..., 1]) + self.dom(cal[..., 2])
        h = torch.cat([self.usr_tok.expand(B, 1, d) + self.pos.weight[:1], evt], dim=1)
        hpad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=pad.device), pad], dim=1)
        h = self.norm(self.hist_enc(h, src_key_padding_mask=hpad))
        return h[:, 0], h[:, 1:], tok_out

    def field_logits(self, hist, tok_out):
        """Dense per-field logits [B,L,V_j], tied to the value embeddings. Static shapes on purpose:
        picking only masked positions (boolean indexing) gives a different tensor size every step,
        which made Apple's MPS backend slow down steadily during training."""
        z = self.pred(torch.cat([tok_out, hist.unsqueeze(2).expand_as(tok_out)], dim=-1))  # B,L,F,d
        return [z[:, :, j] @ self.value_emb[j].weight.T + self.out_bias[j] for j in range(tok_out.shape[2])]

    @torch.no_grad()
    def embed(self, codes, logdt, cal, pad):
        usr, hist, _ = self.forward(codes, logdt, cal, pad)
        mean = (hist * (~pad).unsqueeze(-1)).sum(1) / (~pad).sum(1, keepdim=True).clamp(min=1)
        return torch.cat([usr, mean], dim=-1)


def apply_masks(codes, pad, p_tok=0.15, p_evt=0.10, p_key=0.10, gen_seed=None):
    """PRAGMA's three masking levels. Returns masked codes and bool target mask [B,L,F].
    gen_seed makes the masks reproducible (used for the fixed validation batches)."""
    B, L, nf = codes.shape
    dev = codes.device
    g = None
    if gen_seed is not None:
        g = torch.Generator(device="cpu").manual_seed(gen_seed)
    r = lambda *s: torch.rand(*s, generator=g).to(dev)
    m = r(B, L, nf) < p_tok
    m |= (r(B, L, 1) < p_evt).expand(B, L, nf)
    m |= (r(B, 1, nf) < p_key).expand(B, L, nf)
    m &= ~pad.unsqueeze(-1)
    m &= codes > 1  # never "predict" padding
    masked = codes.masked_fill(m, MASK)
    return masked, m


def mlm_loss(model, hist, tok_out, codes, m, smoothing=0.1):
    """Mean cross-entropy over all masked tokens (unmasked slots are ignored). Returns (loss, None)."""
    logits = model.field_logits(hist, tok_out)
    total = 0.0
    for j, lg in enumerate(logits):
        tgt = codes[..., j].masked_fill(~m[..., j], -100)
        total = total + F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tgt.reshape(-1),
                                        ignore_index=-100, reduction="sum", label_smoothing=smoothing)
    return total / m.sum().clamp(min=1), None


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def save(model, path, extra=None):
    torch.save({"cfg": asdict(model.cfg), "state": model.state_dict(), **(extra or {})}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = Pragma(Config(**ck["cfg"])).to(device)
    model.load_state_dict(ck["state"])
    return model, ck
