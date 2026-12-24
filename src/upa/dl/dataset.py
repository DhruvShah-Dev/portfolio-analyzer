"""GPU-resident panel tensors. Windows are gathered on the fly, using only rows <= t."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtri

from .. import models as M

WINDOW = 60
HS = (5, 21, 63)
MARKET = set(M.MARKET_FEATS)


@dataclass
class Data:
    dates: pd.DatetimeIndex
    tickers: pd.Index
    feats: list[str]
    X: torch.Tensor               # [T,N,F] float16
    ok: torch.Tensor              # [T,N] bool: stock has a full-enough window and a price at t
    Y: dict[str, torch.Tensor]    # [T,N] float32 (NaN = missing)
    vscale: torch.Tensor          # [T,N] float32: vol_63 used to scale returns
    device: str


def _wide(panel: pd.DataFrame, col: str, dates, tickers) -> pd.DataFrame:
    return panel[col].unstack("ticker").reindex(index=dates, columns=tickers)


def is_market(f: str) -> bool:
    return f.startswith("mkt_") or f in MARKET


def build(panel: pd.DataFrame, feats: list[str], device: str = "cuda") -> Data:
    dates = panel.index.get_level_values("date").unique().sort_values()
    tickers = panel.index.get_level_values("ticker").unique()
    T, N, F = len(dates), len(tickers), len(feats)
    X = np.zeros((T, N, F), dtype=np.float16)
    for j, f in enumerate(feats):
        w = _wide(panel, f, dates, tickers)
        if is_market(f):
            s = w.median(axis=1)                                   # same for all stocks
            z = ((s - s.rolling(504, min_periods=126).mean().shift(1)) / s.rolling(504, min_periods=126).std().shift(1)).clip(-4, 4)
            X[:, :, j] = np.repeat(z.fillna(0).values[:, None], N, axis=1)
        else:                                                      # rank-gauss per date: robust to outliers, scale-free
            r = w.rank(axis=1, pct=True).values
            n = np.isfinite(r).sum(1, keepdims=True)
            z = ndtri(np.clip(r * n / (n + 1), 1e-4, 1 - 1e-4))
            X[:, :, j] = np.nan_to_num(z, nan=0.0)
    close = _wide(panel, "close", dates, tickers)
    have = close.notna()
    ok = (have.rolling(WINDOW, min_periods=1).sum() >= 40) & have
    ok.iloc[:WINDOW - 1] = False
    Y = {}
    for h in HS:
        Y[f"rank_{h}"] = _wide(panel, f"fwdrank_{h}", dates, tickers) - 0.5
        Y[f"ret_{h}"] = _wide(panel, f"fwd_{h}", dates, tickers)
    Y["vol_21"] = np.log(_wide(panel, "fwd_vol_21", dates, tickers).where(lambda x: x > 0))
    Y["tb_21"] = _wide(panel, "tb_21", dates, tickers)
    vs = _wide(panel, "vol_63", dates, tickers).clip(lower=0.10)
    to = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device=device)
    return Data(dates, tickers, feats, torch.tensor(X, device=device), torch.tensor(ok.values, device=device),
                {k: to(v.values) for k, v in Y.items()}, to(vs.fillna(0.3).values), device)


def windows(d: Data, t_idx: torch.Tensor, i_idx: torch.Tensor, W: int = WINDOW) -> torch.Tensor:
    """[B,W,F] features for rows t-W+1..t of stock i. Never reads beyond t."""
    ar = torch.arange(-W + 1, 1, device=d.device)
    tt = (t_idx[:, None] + ar[None, :]).clamp(min=0)
    return d.X[tt, i_idx[:, None]].float()


def scaled_ret(d: Data, h: int, t_idx, i_idx) -> torch.Tensor:
    """Forward return in units of the stock's own horizon volatility (homoskedastic target)."""
    s = d.vscale[t_idx, i_idx] * (h / 252) ** 0.5
    return (d.Y[f"ret_{h}"][t_idx, i_idx] / s).clamp(-6, 6)


def date_idx(d: Data, lo: pd.Timestamp, hi: pd.Timestamp, step: int = 1) -> np.ndarray:
    m = (d.dates >= lo) & (d.dates <= hi)
    return np.where(m)[0][::step]
