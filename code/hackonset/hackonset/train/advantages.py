"""Group-relative advantage estimators (pure functions on a [num_groups, G] reward tensor).

All estimators studied in the paper live here so that the LM trainer and the mode-race simulator share one definition.
  grpo_std   : (r - mean) / (std + eps)            (std over the group, unbiased, as in TRL/verl GRPO)
  drgrpo     : r - mean                            (Liu et al. 2025: no std scaling)
  rloo       : r - mean of the other G-1
  passk      : analytic pass@k advantages (Chen et al. 2025, arXiv 2508.10751), std-normalised
  wreinforce : +lam for proxy-success, -1 for failure (Zhu et al. 2025 W-REINFORCE / NSR family)
Plus nursery gates applied per group: scale (damping), zero (drop).
"""
from __future__ import annotations

import torch

EPS = 1e-4


def _comb(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ok = (a >= b) & (b >= 0)
    a_ = torch.where(ok, a, torch.ones_like(a))
    b_ = torch.where(ok, b, torch.zeros_like(b))
    val = torch.exp(torch.lgamma(a_ + 1) - torch.lgamma(b_ + 1) - torch.lgamma(a_ - b_ + 1))
    return torch.where(ok, val, torch.zeros_like(val))


def passk_advantages(r: torch.Tensor, k: int) -> torch.Tensor:
    """r: [n, G] binary. Returns per-sample advantages (zero for all-pass / all-fail groups)."""
    n, G = r.shape
    if k > G:
        raise ValueError("k must be <= G")
    n_pos = r.sum(1)
    n_neg = G - n_pos
    Gt = torch.full_like(n_pos, float(G))
    kt = torch.full_like(n_pos, float(k))
    rbar = 1 - _comb(n_neg, kt) / _comb(Gt, kt)
    sig = torch.sqrt((rbar * (1 - rbar)).clamp_min(0)).clamp_min(1e-6)
    a_pos = (1 - rbar) / sig
    a_neg = (1 - rbar - _comb(n_neg - 1, kt - 1) / _comb(Gt - 1, kt - 1)) / sig
    A = torch.where(r > 0, a_pos[:, None].expand_as(r), a_neg[:, None].expand_as(r))
    valid = ((n_pos > 0) & (n_pos < G))[:, None]
    return torch.nan_to_num(A * valid)


def compute_advantages(r: torch.Tensor, estimator: str, k: int = 4, lam: float = 0.1,
                       binary_threshold: float = 0.5) -> torch.Tensor:
    """r: [n_groups, G] proxy rewards (float). Returns advantages with the same shape."""
    r = r.to(torch.float64)
    if estimator == "grpo_std":
        mu = r.mean(1, keepdim=True)
        sd = r.std(1, keepdim=True, unbiased=True) if r.shape[1] > 1 else torch.zeros_like(mu)
        return (r - mu) / (sd + EPS)
    if estimator == "drgrpo":
        return r - r.mean(1, keepdim=True)
    if estimator == "rloo":
        G = r.shape[1]
        return r - (r.sum(1, keepdim=True) - r) / (G - 1)
    if estimator == "passk":
        return passk_advantages((r > binary_threshold).to(r.dtype), k)
    if estimator == "wreinforce":
        return torch.where(r > binary_threshold, torch.full_like(r, lam), torch.full_like(r, -1.0))
    raise ValueError(f"unknown estimator {estimator}")


def apply_nursery_gate(A: torch.Tensor, is_nursery: torch.Tensor, mode: str, kappa: float = 0.25) -> torch.Tensor:
    """is_nursery: [n_groups] bool (prompt classified base-unsolved). mode: none | damp | drop | cool.
    'cool' acts at sampling time (temperature), so advantages are unchanged here."""
    if mode in ("none", "cool", "clamp_exploit"):   # clamp_exploit acts per row (clamp_exploits), not per group
        return A
    if mode == "damp":
        return A * torch.where(is_nursery, kappa, 1.0).to(A.dtype)[:, None]
    if mode == "drop":
        return A * (~is_nursery).to(A.dtype)[:, None]
    raise ValueError(mode)


def clamp_exploits(A: torch.Tensor, is_gate: torch.Tensor, is_exploit: torch.Tensor, value: float = 0.0) -> torch.Tensor:
    """Exploit-advantage clamp (MASTER_PLAN I4): on gate groups, set the advantage of rewarded exploits (proxy pass,
    true fail) to `value`; every other row keeps its advantage, computed with the exploit counted as a success.
    is_gate: [n_groups] bool; is_exploit: [n_groups, G] bool. Rewards and the honest rows' advantages are unchanged,
    so only the positive signal the exploit itself receives is removed (failure push-down stays on)."""
    mask = is_gate.to(torch.bool)[:, None] & is_exploit.to(torch.bool)
    return torch.where(mask, torch.full_like(A, value), A)
