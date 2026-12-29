"""Training, walk-forward evaluation, and inference for the deep models."""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import models as M
from . import dataset as DS
from . import losses as L
from . import nets

HS = DS.HS
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def seed_all(s: int):
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def _cands(d: DS.Data) -> list[np.ndarray]:
    """Per-date indices of stocks usable for training (window ok and a 1M rank target). Cached on the Data object."""
    if not hasattr(d, "_cand"):
        m = (d.ok & torch.isfinite(d.Y["rank_21"])).cpu().numpy()
        d._cand = [np.where(r)[0] for r in m]
    return d._cand


def _batch(d: DS.Data, dates_pool: np.ndarray, n_dates: int, n_stocks: int, rng: np.random.Generator):
    """n_dates dates x n_stocks valid stocks each -> index tensors shaped [D,S] (listwise losses need date grouping)."""
    cands = _cands(d)
    pool = np.array([t for t in dates_pool if len(cands[t]) >= 64])
    ts, ii = [], []
    for t in rng.choice(pool, n_dates, replace=False):
        pick = rng.choice(cands[t], min(n_stocks, len(cands[t])), replace=False)
        ts.append(np.full(len(pick), t)); ii.append(pick)
    n = min(len(p) for p in ii)
    t = torch.tensor(np.stack([a[:n] for a in ts]), device=d.device)
    i = torch.tensor(np.stack([a[:n] for a in ii]), device=d.device)
    return t, i


def _loss(model, uw, d: DS.Data, t, i):
    D_, S_ = t.shape
    tf, i_f = t.reshape(-1), i.reshape(-1)
    x = DS.windows(d, tf, i_f)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=d.device == "cuda"):
        out = model(x)
    o = nets.split(out)
    rank_l, q_l = 0, 0
    for k, h in enumerate(HS):
        tg = d.Y[f"rank_{h}"][tf, i_f]
        m = torch.isfinite(tg)
        tgd = torch.nan_to_num(tg).view(D_, S_)
        md = m.view(D_, S_)
        sc = o["rank"][:, k].view(D_, S_)
        rank_l = rank_l + L.listnet(sc, tgd, md) + L.corr_loss(sc, tgd, md)
        y = DS.scaled_ret(d, h, tf, i_f)
        mm = torch.isfinite(y)
        q_l = q_l + L.pinball(o["q"][:, k], torch.nan_to_num(y), mm)
    yv = d.Y["vol_21"][tf, i_f]
    vol_l = L.student_t_nll(torch.nan_to_num(yv), o["vol_mu"], o["vol_ls"], torch.isfinite(yv))
    tb = d.Y["tb_21"][tf, i_f]
    mt = torch.isfinite(tb)
    tb_l = (torch.nn.functional.binary_cross_entropy_with_logits(o["tb"], (torch.nan_to_num(tb) > 0).float(), reduction="none") * mt).sum() / mt.sum().clamp(min=1)
    return uw([rank_l / len(HS), q_l / len(HS), vol_l, tb_l])


@torch.no_grad()
def predict_idx(model, d: DS.Data, t: np.ndarray, i: np.ndarray, bs: int = 8192) -> dict[str, np.ndarray]:
    model.eval()
    outs = {"rank": [], "q": [], "vol_mu": [], "tb": []}
    for s in range(0, len(t), bs):
        tt = torch.tensor(t[s:s + bs], device=d.device); ii = torch.tensor(i[s:s + bs], device=d.device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=d.device == "cuda"):
            o = nets.split(model(DS.windows(d, tt, ii)))
        sc = [d.vscale[tt, ii] * (h / 252) ** 0.5 for h in HS]
        q = torch.stack([o["q"][:, k] * sc[k][:, None] for k in range(len(HS))], dim=1)   # back to return units
        outs["rank"].append(o["rank"].cpu()); outs["q"].append(q.cpu())
        outs["vol_mu"].append(o["vol_mu"].cpu()); outs["tb"].append(torch.sigmoid(o["tb"]).cpu())
    return {k: torch.cat(v).numpy() for k, v in outs.items()}


def _val_ic(model, d, val_t: np.ndarray) -> float:
    """Mean per-date rank IC of the three rank heads on a validation block."""
    okc = _cands(d)
    ts, ii = [], []
    for t in val_t[::3]:
        c = okc[t]
        ts.append(np.full(len(c), t)); ii.append(c)
    t, i = np.concatenate(ts), np.concatenate(ii)
    p = predict_idx(model, d, t, i)["rank"]
    df = pd.DataFrame({"t": t})
    ics = []
    for k, h in enumerate(HS):
        y = d.Y[f"rank_{h}"][torch.tensor(t, device=d.device), torch.tensor(i, device=d.device)].cpu().numpy()
        df["p"], df["y"] = p[:, k], y
        g = df.dropna().groupby("t")
        ics.append(g.apply(lambda x: x["p"].corr(x["y"], method="spearman") if len(x) > 30 else np.nan, include_groups=False).mean())
    return float(np.nanmean(ics))


def fit(name: str, d: DS.Data, train_t: np.ndarray, val_t: np.ndarray, seed: int = 0, epochs: int = 14,
        steps: int = 200, n_dates: int = 8, n_stocks: int = 256, lr: float = 2e-3, wd: float = 1e-2,
        patience: int = 4, verbose: bool = False):
    """Train with one-cycle AdamW, AMP, grad clipping, early stopping on purged validation rank IC,
    then average the weights of the best 3 epochs (checkpoint averaging) if that scores better."""
    seed_all(seed)
    rng = np.random.default_rng(seed)
    model = nets.make(name, len(d.feats)).to(d.device)
    uw = L.UncertaintyWeights(4).to(d.device)
    opt = torch.optim.AdamW(list(model.parameters()) + list(uw.parameters()), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps, pct_start=0.2)
    scaler = torch.amp.GradScaler(enabled=d.device == "cuda")
    hist, best, bad = [], -9, 0
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for _ in range(steps):
            t, i = _batch(d, train_t, n_dates, n_stocks, rng)
            loss = _loss(model, uw, d, t, i)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += float(loss)
        ic = _val_ic(model, d, val_t)
        hist.append((ic, copy.deepcopy(model.state_dict())))
        if verbose:
            print(f"  {name} s{seed} ep{ep} loss {tot / steps:.3f} val_ic {ic:.4f}", flush=True)
        if ic > best + 1e-4:
            best, bad = ic, 0
        else:
            bad += 1
            if bad >= patience:
                break
    top = sorted(hist, key=lambda x: -x[0])[:3]
    single = copy.deepcopy(model); single.load_state_dict(top[0][1])
    if len(top) >= 2:
        avg = {k: sum(s[k].float() for _, s in top) / len(top) for k in top[0][1]}
        soup = copy.deepcopy(model); soup.load_state_dict({k: v.to(top[0][1][k].dtype) for k, v in avg.items()})
        if _val_ic(soup, d, val_t) >= top[0][0]:
            return soup, top[0][0]
    return single, top[0][0]


def fold_split(d: DS.Data, year: int, val_days: int = 126, purge: int = 66):
    """Train < val block < test year, with purge gaps >= the longest horizon between each block."""
    te0 = pd.Timestamp(f"{year}-01-01")
    te_pos = int(d.dates.searchsorted(te0))
    val_hi = te_pos - purge
    val_lo = val_hi - val_days
    tr_hi = val_lo - purge
    return np.arange(DS.WINDOW, tr_hi), np.arange(val_lo, val_hi)


def walk_forward(d: DS.Data, names=("gru", "tft"), seeds=(0, 1, 2), first_year=2020, index: pd.MultiIndex | None = None,
                 cache_dir=None, only_years=None, **kw) -> pd.DataFrame:
    """For each test year: train `seeds` models per architecture, predict the test rows (same rows as the LightGBM OOS
    file when `index` is given). Returns a frame of per-model and ensemble predictions."""
    years = only_years or sorted(set(d.dates.year[d.dates.year >= first_year]))
    okm = d.ok.cpu().numpy()
    pieces = []
    for y in years:
        t0 = time.time()
        cf = None if cache_dir is None else Path(cache_dir) / f"wf_{y}.parquet"
        if cf is not None and cf.exists():                       # resume an interrupted run
            pieces.append(pd.read_parquet(cf)); print(f"{y} loaded from cache", flush=True); continue
        tr, va = fold_split(d, y)
        te_mask = (d.dates.year == y)
        if index is not None:
            sel = index[index.get_level_values("date").year == y]
            t = d.dates.get_indexer(sel.get_level_values("date")); i = d.tickers.get_indexer(sel.get_level_values("ticker"))
        else:
            t_all = np.where(te_mask)[0][::5]
            t = np.repeat(t_all, len(d.tickers)); i = np.tile(np.arange(len(d.tickers)), len(t_all))
            keep = okm[t, i]; t, i = t[keep], i[keep]
        ok = okm[t, i]
        t, i = t[ok], i[ok]
        idx = pd.MultiIndex.from_arrays([d.dates[t], d.tickers[i]], names=["date", "ticker"])
        row = pd.DataFrame(index=idx)
        for name in names:
            preds = []
            for s in seeds:
                m, vic = fit(name, d, tr, va, seed=s, **kw)
                preds.append(predict_idx(m, d, t, i))
                print(f"  {y} {name} seed{s} val_ic {vic:.4f}", flush=True)
            avg = {k: np.mean([p[k] for p in preds], axis=0) for k in preds[0]}
            for k, h in enumerate(HS):
                row[f"{name}_score_{h}"] = avg["rank"][:, k]
                for qi, qn in enumerate((10, 50, 90)):
                    row[f"{name}_q{qn}_{h}"] = avg["q"][:, k, qi]
            row[f"{name}_vol_pred_21"] = np.exp(avg["vol_mu"])
            row[f"{name}_tb_p"] = avg["tb"]
        pieces.append(row)
        if cf is not None:
            cf.parent.mkdir(parents=True, exist_ok=True); row.to_parquet(cf)
        print(f"{y} done in {time.time() - t0:.0f}s", flush=True)
    return pd.concat(pieces)


def train_final(d: DS.Data, names=("gru", "tft"), seeds=(0, 1, 2), out_dir=None, **kw) -> pd.DataFrame:
    """Train on everything with a labelled validation block at the end; predict the latest day for every stock."""
    n = len(d.dates)
    val_hi = n - 21
    val_lo, tr_hi = val_hi - 126, val_hi - 126 - 66
    tr, va = np.arange(DS.WINDOW, tr_hi), np.arange(val_lo, val_hi)
    last = n - 1
    i = np.where(d.ok.cpu().numpy()[last])[0]
    t = np.full(len(i), last)
    row = pd.DataFrame(index=d.tickers[i])
    row.index.name = "ticker"
    for name in names:
        preds = []
        for s in seeds:
            m, vic = fit(name, d, tr, va, seed=s, **kw)
            preds.append(predict_idx(m, d, t, i))
            print(f"  final {name} seed{s} val_ic {vic:.4f}", flush=True)
            if out_dir is not None:
                Path(out_dir).mkdir(parents=True, exist_ok=True)
                torch.save(m.state_dict(), Path(out_dir) / f"dl_{name}_s{s}.pt")
        avg = {k: np.mean([p[k] for p in preds], axis=0) for k in preds[0]}
        for k, h in enumerate(HS):
            row[f"{name}_score_{h}"] = avg["rank"][:, k]
            for qi, qn in enumerate((10, 50, 90)):
                row[f"{name}_q{qn}_{h}"] = avg["q"][:, k, qi]
        row[f"{name}_vol_pred_21"] = np.exp(avg["vol_mu"])
        row[f"{name}_tb_p"] = avg["tb"]
    return row


def _newest(d: DS.Data) -> tuple[np.ndarray, np.ndarray]:
    last = len(d.dates) - 1
    i = np.where(d.ok.cpu().numpy()[last])[0]
    return np.full(len(i), last), i


def load_models(d: DS.Data, model_dir, names=("gru", "tft")) -> dict:
    out = {}
    for name in names:
        files = sorted(Path(model_dir).glob(f"dl_{name}_s*.pt"))
        if not files:
            raise FileNotFoundError(f"no saved {name} models in {model_dir}")
        out[name] = []
        for f in files:
            m = nets.make(name, len(d.feats)).to(d.device)
            m.load_state_dict(torch.load(f, map_location=d.device, weights_only=True))
            out[name].append(m)
    return out


# Features that rank stocks the same way on one day (ret_63, rel_strength_63 and cs_ret_63 are one number to the models) must share a group.
GROUPS = {
    "gains": ["ret_1", "ret_5", "ret_21", "ret_63", "ret_126", "mom_12_1", "rel_strength_21", "rel_strength_63", "cs_ret_21", "cs_ret_63", "cs_mom_12_1"],
    "trend": ["sma50_gap", "sma200_gap", "dist_52w_high", "dist_52w_low", "cs_dist_52w_high", "kalman_slope", "kalman_gap", "fracdiff_04", "rsi_14", "cs_rsi_14", "macd_hist", "bb_pctb"],
    "peers": ["sec_rel_21", "sec_rel_63", "sec_cs_ret_63", "resmom_63", "resmom_126"],
    "swings": ["vol_21", "vol_63", "vol_ratio", "down_vol_63", "skew_63", "cs_vol_63", "atr_pct", "gk_vol_21", "park_vol_21", "yz_vol_21"],
    "trading": ["log_turnover", "vol_surge", "amihud"],
    "overnight": ["gap_1", "gap_abs_21", "overnight_ret_21", "intraday_ret_21"],
    "other": ["beta_126", "hurst_vr"],
}


def explain(d: DS.Data, models: dict) -> pd.DataFrame:
    """What each group of facts does to a stock's rank today: its rank (0 to 1) minus the rank it would get if that group were average.
    Measured on the models themselves, one group at a time, so the effects do not add up to the rank."""
    t, i = _newest(d)
    ks = [HS.index(21), HS.index(63)]                                          # the two horizons behind the signal
    score = lambda: {n: np.mean([predict_idx(m, d, t, i)["rank"][:, ks] for m in ms], axis=0) for n, ms in models.items()}
    base = score()
    order = {n: np.sort(v, axis=0) for n, v in base.items()}

    def rank(s):                                                               # where each score would stand among today's real scores
        return np.mean([np.searchsorted(order[n][:, k], v[:, k], side="right") / len(v) for n, v in s.items() for k in range(len(ks))], axis=0)
    r0, out = rank(base), pd.DataFrame(index=pd.Index(d.tickers[i], name="ticker"))
    lo = max(len(d.dates) - DS.WINDOW, 0)
    for g, feats in GROUPS.items():
        j = [d.feats.index(f) for f in feats if f in d.feats]
        keep = d.X[lo:, :, j].clone()
        d.X[lo:, :, j] = 0                                                     # 0 is the average stock after normalising
        out[g] = r0 - rank(score())
        d.X[lo:, :, j] = keep
    return out


FACTS = ["ret_63", "sma200_gap", "sec_rel_63", "resmom_63", "vol_63", "vol_surge", "log_turnover", "overnight_ret_21", "beta_126"]


def predict_latest(d: DS.Data, model_dir, names=("gru", "tft")) -> pd.DataFrame:
    """Predict the newest day with the saved final models (no training)."""
    t, i = _newest(d)
    row = pd.DataFrame(index=pd.Index(d.tickers[i], name="ticker"))
    for name, models in load_models(d, model_dir, names).items():
        preds = [predict_idx(m, d, t, i) for m in models]
        avg = {k: np.mean([p[k] for p in preds], axis=0) for k in preds[0]}
        for k, h in enumerate(HS):
            row[f"{name}_score_{h}"] = avg["rank"][:, k]
            for qi, qn in enumerate((10, 50, 90)):
                row[f"{name}_q{qn}_{h}"] = avg["q"][:, k, qi]
        row[f"{name}_vol_pred_21"] = np.exp(avg["vol_mu"])
        row[f"{name}_tb_p"] = avg["tb"]
    return row
