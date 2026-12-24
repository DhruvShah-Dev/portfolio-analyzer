"""Two small sequence models. Input [B, W, F] (last W days of features), output [B, 3*3 + 3*... ] split by `split`."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as Fn

HS = (5, 21, 63)
N_OUT = len(HS) * 4 + 2 + 1      # per horizon: rank, q-mid, q-low gap, q-high gap; vol (mu, log_s); triple-barrier logit


def split(out: torch.Tensor) -> dict[str, torch.Tensor]:
    """Heads -> named tensors. Quantiles are built so q10 <= q50 <= q90 always (no crossing)."""
    b = out.float()
    k = len(HS)
    rank = b[:, :k]
    mid = b[:, k:2 * k]
    lo = mid - Fn.softplus(b[:, 2 * k:3 * k]) - 1e-3
    hi = mid + Fn.softplus(b[:, 3 * k:4 * k]) + 1e-3
    return {"rank": rank, "q": torch.stack([lo, mid, hi], dim=2),           # [B,H,3]
            "vol_mu": b[:, 4 * k], "vol_ls": b[:, 4 * k + 1].clamp(-3, 2), "tb": b[:, 4 * k + 2]}


class AdditiveAttention(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.w, self.v = nn.Linear(d, d), nn.Linear(d, 1, bias=False)

    def forward(self, h):                                    # h [B,W,d]
        a = torch.softmax(self.v(torch.tanh(self.w(h))).squeeze(-1), dim=1)
        return (a.unsqueeze(-1) * h).sum(1), a


class GRUAttn(nn.Module):
    """Linear embed -> 2-layer GRU -> additive attention over time -> MLP heads."""

    def __init__(self, n_feat: int, d: int = 64, drop: float = 0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_feat, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(drop))
        self.gru = nn.GRU(d, d, num_layers=2, batch_first=True, dropout=drop)
        self.att = AdditiveAttention(d)
        self.head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(drop), nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, N_OUT))

    def forward(self, x):
        h, _ = self.gru(self.inp(x))
        ctx, _ = self.att(h)
        return self.head(torch.cat([ctx, h[:, -1]], dim=1))


class GRN(nn.Module):
    """Gated residual network (Lim et al., TFT): ELU MLP, GLU gate, residual, layer norm."""

    def __init__(self, d_in: int, d: int, d_out: int | None = None, drop: float = 0.1):
        super().__init__()
        d_out = d_out or d
        self.fc1, self.fc2 = nn.Linear(d_in, d), nn.Linear(d, d)
        self.gate = nn.Linear(d, 2 * d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.norm, self.drop = nn.LayerNorm(d_out), nn.Dropout(drop)

    def forward(self, x):
        h = self.fc2(Fn.elu(self.fc1(x)))
        h = Fn.glu(self.gate(self.drop(h)), dim=-1)
        return self.norm(self.skip(x) + h)


class TFTLite(nn.Module):
    """Variable-selection gate -> LSTM encoder -> gated skip -> multi-head self-attention (last step as query) -> GRN -> heads."""

    def __init__(self, n_feat: int, d: int = 48, heads: int = 4, drop: float = 0.15):
        super().__init__()
        self.sel = nn.Sequential(GRN(n_feat, d, n_feat, drop), nn.Softmax(dim=-1))      # per-step feature weights
        self.emb = nn.Linear(n_feat, d)
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.post = GRN(d, d, d, drop)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.out = GRN(2 * d, d, d, drop)
        self.head = nn.Linear(d, N_OUT)

    def forward(self, x):
        g = self.sel(x)                                     # [B,W,F] variable importance
        e = self.emb(x * g * x.shape[-1] ** 0.5)
        h, _ = self.lstm(e)
        h = self.post(h + e)
        q = h[:, -1:, :]
        a, _ = self.attn(q, h, h, need_weights=False)
        z = self.norm(a + q).squeeze(1)
        return self.head(self.out(torch.cat([z, h[:, -1]], dim=1)))


def make(name: str, n_feat: int) -> nn.Module:
    return {"gru": GRUAttn, "tft": TFTLite}[name](n_feat)
