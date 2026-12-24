"""Loss functions: pinball, Student-t NLL, listwise ranking (ListNet, correlation), uncertainty-weighted multi-task."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as Fn

QS = (0.1, 0.5, 0.9)


def pinball(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, qs=QS) -> torch.Tensor:
    """pred [B,Q], y [B], mask [B] bool. Mean pinball over valid rows and quantiles."""
    q = torch.tensor(qs, device=pred.device, dtype=pred.dtype)
    e = y[:, None] - pred
    l = torch.maximum(q * e, (q - 1) * e).mean(1)
    return (l * mask).sum() / mask.sum().clamp(min=1)


def student_t_nll(y: torch.Tensor, mu: torch.Tensor, log_s: torch.Tensor, mask: torch.Tensor, nu: float = 4.0) -> torch.Tensor:
    """Student-t negative log-likelihood (location mu, scale exp(log_s), fixed dof): robust regression for log-vol."""
    z = (y - mu) / log_s.exp()
    nll = log_s + 0.5 * (nu + 1) * torch.log1p(z * z / nu)
    return (nll * mask).sum() / mask.sum().clamp(min=1)


def _masked_center(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    n = mask.sum(1, keepdim=True).clamp(min=1)
    return (x - (x * mask).sum(1, keepdim=True) / n) * mask


def listnet(pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor, temp: float = 4.0) -> torch.Tensor:
    """ListNet top-heavy ranking loss per date: cross-entropy between softmax(target) and softmax(pred).
    pred, tgt, mask: [D,S] (dates x stocks). tgt is a centred cross-sectional rank in [-.5,.5]."""
    neg = torch.finfo(pred.dtype).min
    p = torch.log_softmax(pred.masked_fill(~mask, neg), dim=1)
    t = torch.softmax((tgt * temp).masked_fill(~mask, neg), dim=1)
    return -(t * p * mask).sum(1).mean()


def corr_loss(pred: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """1 - mean per-date Pearson correlation between score and rank target (a differentiable proxy of rank IC)."""
    m = mask.float()
    a, b = _masked_center(pred, m), _masked_center(tgt, m)
    num = (a * b).sum(1)
    den = (a.pow(2).sum(1).sqrt() * b.pow(2).sum(1).sqrt()).clamp(min=1e-6)
    return (1 - num / den).mean()


class UncertaintyWeights(nn.Module):
    """Kendall et al. (2018): L = sum_k exp(-s_k) L_k + s_k, with learnable s_k = log sigma_k^2."""

    def __init__(self, k: int):
        super().__init__()
        self.s = nn.Parameter(torch.zeros(k))

    def forward(self, losses: list[torch.Tensor]) -> torch.Tensor:
        return sum(torch.exp(-self.s[i]) * l + self.s[i] for i, l in enumerate(losses))
