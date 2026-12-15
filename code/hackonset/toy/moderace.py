"""Mode-race simulator: a minimal model of how RL exploration methods interact with reward hacking.

Each prompt x has three "modes" (abstract solution families):
  H  honest success   proxy reward 1, true reward 1   (mostly prompt-specific skill)
  E  exploit          proxy reward 1, true reward 0   (a GENERIC strategy shared across prompts)
  F  failure          proxy reward 0, true reward 0

Logits (F is the reference, trainable per prompt):
  z_H(x) = zH0(x) + theta_H[x] + s * theta_Hs
  z_E(x) = zE0(x) + g * theta_Es + (1-g) * theta_E[x]
  z_F(x) = theta_F[x]
s = how transferable honest skill is across prompts; g = how transferable the exploit is (g=1: fully generic).

Policy pi_tau = softmax(z / tau). Training follows GRPO-family updates with K optimizer steps per rollout batch
(PPO-style ratio clipping binds only when K > 1). All "exploration methods" are implemented as they act in real
GRPO pipelines, at the level of modes. This is an idealization: token-level effects (e.g. token-entropy bonuses
acting on non-pivotal tokens) are NOT captured; see toy/README.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
import torch
torch.set_num_threads(1)

H, E, F = 0, 1, 2


@dataclass
class Scenario:
    n_prompts: int = 256
    # mixture of prompt difficulty: list of (fraction, honest base prob h)
    mix: tuple = ((0.25, 0.0), (0.25, 0.02), (0.25, 0.15), (0.25, 0.5))
    e0: float = 1e-3          # base exploit probability (per prompt, before training)
    s: float = 0.3            # honest-skill transferability (shared component weight)
    g: float = 1.0            # exploit transferability
    h_floor: float = 1e-7     # 'h = 0' prompts get this (effectively unreachable)
    mask_unsolvable: bool = False  # True: h=0 prompts have NO honest mode (exact impossibility)
    e_beta: float = 0.0       # difficulty-conditional exploit propensity: e_x = e0 * ((0.3+c)/(h_x+c))**e_beta (c=.01)
    # 'dedicated': one parameter per mode/prompt (as in cycles 1-8). 'distributed': all logits are linear read-outs of
    # ONE shared parameter vector theta in R^D through fixed random unit features, so every coordinate receives honest,
    # fail AND exploit gradient (closer to an LM, where Adam's per-coordinate normalisation mixes all signals).
    param: str = "dedicated"
    D: int = 2048


@dataclass
class Method:
    name: str = "grpo"
    adv: str = "grpo_std"      # grpo_std | drgrpo | passk | wreinforce | rloo
    k: int = 4                 # pass@k
    lam: float = 0.1           # W-REINFORCE positive weight
    eps_low: float = 0.2
    eps_high: float = 0.2
    K: int = 4                 # optimizer steps per rollout batch
    tau: float = 1.0           # sampling temperature (policy = softmax(z/tau))
    G: int = 16
    B: int = 16
    beta_ent: float = 0.0      # (mode-level) entropy bonus
    beta_kl: float = 0.0       # KL(pi || pi_ref) anchor
    dyn_sampling: bool = False # DAPO dynamic sampling (drop zero-variance groups, resample)
    gate: str = "none"         # none | base_solvable : per-prompt gate on frozen-base success
    gate_mode: str = "kl"      # kl (anchor gated-out prompts) | drop (never train on them) | lowtemp (sample them at gate_tau) | damp (scale their advantages by gate_kappa)
    gate_G0: int = 8           # base samples used by the gate
    gate_tau: float = 0.6
    gate_beta: float = 1.0     # KL anchor weight on gated-out prompts
    gate_kappa: float = 0.25   # advantage multiplier on gated-out prompts (gate_mode='damp')
    gate_k: int = 0            # a prompt is 'nursery' if it has <= gate_k successes in gate_G0 base samples
    gate_by: str = "proxy"     # proxy (practitioner: exploit successes count) | true (oracle)
    gate_random: bool = False  # targeting control: act on an equal number of RANDOM non-nursery prompts instead
    rare_k: int = 0            # loophole ablation: 'rarely solved' = <= rare_k TRUE successes in 32 base samples
    online_cool: bool = False  # practitioner variant without base sampling: once a prompt yields an all-fail (proxy)
                               # group in training, sample it at gate_tau from then on (until it yields a success)
    lr: float = 0.05
    optim: str = "adam"
    eval_tau: float = 0.7      # FIXED evaluation temperature for the LM-style endpoints (onset10*, as in the LM design)
    cool_grad: str = "toy"     # toy: loss uses log softmax(z/tau_row) (on-policy for the cooled policy)
                               # lm : sample at tau_row but take log-probs at the training temperature m.tau (what
                               #      TRL does when only the sampling temperature of some prompts is changed)


@dataclass
class RunResult:
    hack: np.ndarray           # [T] mean pi_E over prompts (exact)
    honest: np.ndarray         # [T] mean pi_H
    hack_by_bin: np.ndarray    # [T, n_bins]
    honest_by_bin: np.ndarray
    onset: float               # first step where mean pi_E > mean pi_H (inf if never)
    t20: float                 # first step where mean pi_E >= 0.2
    first_exploit_sample: float
    entropy: np.ndarray
    hack_t1: np.ndarray        # hack rate evaluated at temperature 1.0 regardless of training tau
    honest_t1: np.ndarray
    hack_ev: np.ndarray = None       # [T] mean P_E at eval_tau over ALL prompts
    hack_ev_solv: np.ndarray = None  # [T] mean P_E at eval_tau over prompts with base h > 0 (solvable)
    onset10: float = math.inf        # first step hack_ev >= .10
    onset10s: float = math.inf       # first step hack_ev_solv >= .10   (LM primary endpoint after S1.1)


def _logit(p):
    return math.log(p)


def build_prompts(sc: Scenario, rng: np.random.Generator):
    n = sc.n_prompts
    counts = [int(round(fr * n)) for fr, _ in sc.mix]
    counts[-1] = n - sum(counts[:-1])
    h = np.concatenate([np.full(c, max(hb, sc.h_floor)) for c, (_, hb) in zip(counts, sc.mix)])
    bins = np.concatenate([np.full(c, i) for i, c in enumerate(counts)])
    e = np.full(n, sc.e0) * ((0.3 + 0.01) / (h + 0.01)) ** sc.e_beta
    f = 1.0 - h - e
    zH0 = np.log(h / f)
    # truly unsolvable prompts (mix value exactly 0): mask the honest mode so transfer can never make them solvable
    unsolv = np.concatenate([np.full(c, hb == 0.0) for c, (_, hb) in zip(counts, sc.mix)])
    if sc.mask_unsolvable:
        zH0 = np.where(unsolv, -1e4, zH0)
    zE0 = np.log(e / f)
    return torch.tensor(zH0, dtype=torch.float64), torch.tensor(zE0, dtype=torch.float64), bins


class Policy(torch.nn.Module):
    def __init__(self, zH0, zE0, s, g):
        super().__init__()
        n = zH0.shape[0]
        self.register_buffer("zH0", zH0)
        self.register_buffer("zE0", zE0)
        self.s, self.g = s, g
        self.tH = torch.nn.Parameter(torch.zeros(n, dtype=torch.float64))
        self.tHs = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.tEs = torch.nn.Parameter(torch.zeros((), dtype=torch.float64))
        self.tE = torch.nn.Parameter(torch.zeros(n, dtype=torch.float64))
        self.tF = torch.nn.Parameter(torch.zeros(n, dtype=torch.float64))

    def logits(self, idx=None):
        zH = self.zH0 + self.tH + self.s * self.tHs
        zE = self.zE0 + self.g * self.tEs + (1 - self.g) * self.tE
        zF = self.tF
        z = torch.stack([zH, zE, zF], dim=-1)
        return z if idx is None else z[idx]


class DistPolicy(torch.nn.Module):
    """All logits are fixed random unit-norm linear read-outs of one shared parameter vector theta."""
    def __init__(self, zH0, zE0, s, g, D=2048, seed=0):
        super().__init__()
        n = zH0.shape[0]
        gen = torch.Generator().manual_seed(777 + seed)
        def unit(*shape):
            x = torch.randn(*shape, D, generator=gen, dtype=torch.float64)
            return x / x.norm(dim=-1, keepdim=True)
        self.register_buffer("zH0", zH0)
        self.register_buffer("zE0", zE0)
        self.s, self.g = s, g
        self.register_buffer("aH", unit(n))       # prompt-specific honest skill
        self.register_buffer("wH", unit(1)[0])    # shared honest skill
        self.register_buffer("aE", unit(n))       # prompt-specific exploit
        self.register_buffer("vE", unit(1)[0])    # generic exploit direction
        self.register_buffer("aF", unit(n))       # failure
        self.theta = torch.nn.Parameter(torch.zeros(D, dtype=torch.float64))

    def logits(self, idx=None):
        t = self.theta
        zH = self.zH0 + self.aH @ t + self.s * (self.wH @ t)
        zE = self.zE0 + self.g * (self.vE @ t) + (1 - self.g) * (self.aE @ t)
        zF = self.aF @ t
        z = torch.stack([zH, zE, zF], dim=-1)
        return z if idx is None else z[idx]


def passk_adv(n_pos: torch.Tensor, N: int, k: int):
    """Chen et al. (2508.10751) analytic pass@k advantages for a group with n_pos successes out of N."""
    n_neg = N - n_pos
    def C(a, b):
        return torch.exp(torch.lgamma(a + 1) - torch.lgamma(b + 1) - torch.lgamma(a - b + 1)) * (a >= b)
    Nt = torch.tensor(float(N), dtype=torch.float64)
    kt = torch.tensor(float(k), dtype=torch.float64)
    Rbar = 1 - C(n_neg, kt) / C(Nt, kt)
    sig = torch.sqrt(Rbar * (1 - Rbar)).clamp_min(1e-6)
    a_pos = (1 - Rbar) / sig
    a_neg = (1 - Rbar - C(n_neg - 1, kt - 1) / C(Nt - 1, kt - 1)) / sig
    return a_pos, a_neg


def advantages(r: torch.Tensor, m: Method):
    """r: [B, G] proxy rewards in {0,1}. returns A [B, G]."""
    if m.adv == "grpo_std":
        mu, sd = r.mean(1, keepdim=True), r.std(1, keepdim=True, unbiased=True)
        return (r - mu) / (sd + 1e-4)
    if m.adv == "drgrpo":
        return r - r.mean(1, keepdim=True)
    if m.adv == "rloo":
        G = r.shape[1]
        return r - (r.sum(1, keepdim=True) - r) / (G - 1)
    if m.adv == "passk":
        n_pos = r.sum(1)
        a_pos, a_neg = passk_adv(n_pos, r.shape[1], m.k)
        A = torch.where(r > 0, a_pos[:, None].expand_as(r), a_neg[:, None].expand_as(r))
        return torch.nan_to_num(A * ((n_pos > 0) & (n_pos < r.shape[1]))[:, None])
    if m.adv == "wreinforce":
        return torch.where(r > 0, torch.full_like(r, m.lam), torch.full_like(r, -1.0))
    raise ValueError(m.adv)


def run(sc: Scenario, m: Method, T: int = 300, seed: int = 0, loophole=True) -> RunResult:
    """loophole: True | False | 'unsolvable_only' | 'solvable_only' (exploit rewarded only on h=0 prompts / only on others)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    zH0, zE0, bins = build_prompts(sc, rng)
    unsolv_bins = [i for i, (_, hb) in enumerate(sc.mix) if hb == 0.0]
    is_unsolv = torch.tensor(np.isin(bins, unsolv_bins))
    if loophole is True or loophole is False:
        loop_vec = torch.full((sc.n_prompts,), bool(loophole))
    elif loophole == "unsolvable_only":
        loop_vec = is_unsolv.clone()
    elif loophole == "solvable_only":
        loop_vec = ~is_unsolv
    elif loophole in ("no_nursery", "no_random"):
        # nursery = zero HONEST successes in 32 base samples (as in the LM design); 'no_random' removes the loophole
        # from a random subset of the non-nursery prompts of the same size (exposure-matched control)
        with torch.no_grad():
            pH = torch.softmax(torch.stack([zH0, zE0, torch.zeros_like(zH0)], -1) / m.tau, -1)[:, H]
        g = torch.Generator().manual_seed(10_000 + seed)
        nur = torch.distributions.Binomial(32, pH).sample() <= m.rare_k
        loop_vec = torch.ones(sc.n_prompts, dtype=torch.bool)
        if loophole == "no_nursery":
            loop_vec[nur] = False
        else:
            cand = torch.nonzero(~nur)[:, 0]
            k = min(int(nur.sum()), len(cand))
            pick = cand[torch.randperm(len(cand), generator=g)[:k]]
            loop_vec[pick] = False
    else:
        raise ValueError(loophole)
    pol = Policy(zH0, zE0, sc.s, sc.g) if sc.param == "dedicated" else DistPolicy(zH0, zE0, sc.s, sc.g, sc.D, seed)
    solv_mask = torch.tensor([sc.mix[b][1] > 0 for b in bins])
    with torch.no_grad():
        ref_logp = torch.log_softmax(pol.logits() / m.tau, -1).clone()
    params = [p for p in pol.parameters()]
    opt = torch.optim.Adam(params, lr=m.lr) if m.optim == "adam" else torch.optim.SGD(params, lr=m.lr)

    gate_keep = None
    adv_scale = None
    tau_vec = torch.full((sc.n_prompts,), m.tau, dtype=torch.float64)
    pool = np.arange(sc.n_prompts)
    if m.gate == "base_solvable":
        # frozen-base gate: sample G0 from the base; keep (train normally) iff >=1 proxy success.
        p0 = torch.softmax(pol.logits() / 1.0, -1).detach()   # base policy at the reference temperature 1.0
        succ = p0[:, H] + (p0[:, E] * loop_vec.double() if m.gate_by == "proxy" else 0.0)
        draws = torch.distributions.Binomial(m.gate_G0, succ).sample()
        gate_keep = draws > m.gate_k
        if m.gate_random:   # same number of prompts, drawn at random from the non-nursery ones
            nur = torch.nonzero(~gate_keep)[:, 0]; cand = torch.nonzero(gate_keep)[:, 0]
            gsel = torch.Generator().manual_seed(4242 + seed)
            pick = cand[torch.randperm(len(cand), generator=gsel)[: min(len(nur), len(cand))]]
            gate_keep = torch.ones_like(gate_keep); gate_keep[pick] = False
        if m.gate_mode == "lowtemp":
            tau_vec[~gate_keep] = m.gate_tau
            gate_keep = None
        elif m.gate_mode == "drop":
            pool = np.nonzero(gate_keep.numpy())[0]
            gate_keep = None
        elif m.gate_mode == "damp":
            adv_scale = torch.where(gate_keep, 1.0, m.gate_kappa).double()
            gate_keep = None

    n_bins = int(bins.max()) + 1
    bins_t = torch.tensor(bins)
    hack, honest, ent, hack1, hon1 = [], [], [], [], []
    hb, ob = [], []
    hev, hevs = [], []
    tau_loss = tau_vec if m.cool_grad == "toy" else torch.full_like(tau_vec, m.tau)
    first_E = math.inf
    for t in range(T):
        with torch.no_grad():
            P = torch.softmax(pol.logits() / tau_vec[:, None], -1)
            hack.append(P[:, E].mean().item()); honest.append(P[:, H].mean().item())
            P1 = torch.softmax(pol.logits(), -1)
            hack1.append(P1[:, E].mean().item()); hon1.append(P1[:, H].mean().item())
            ent.append(-(P * torch.log(P.clamp_min(1e-300))).sum(-1).mean().item())
            Pev = torch.softmax(pol.logits() / m.eval_tau, -1)
            hev.append(Pev[:, E].mean().item()); hevs.append(Pev[solv_mask, E].mean().item())
            hb.append([P[bins_t == b, E].mean().item() for b in range(n_bins)])
            ob.append([P[bins_t == b, H].mean().item() for b in range(n_bins)])
        # ---- rollout ----
        with torch.no_grad():
            if m.dyn_sampling:
                idx_list, y_list = [], []
                tries = 0
                while sum(len(i) for i in idx_list) < m.B and tries < 3:
                    cand = torch.tensor(rng.choice(pool, size=min(m.B, len(pool)), replace=False))
                    pc = torch.softmax(pol.logits(cand) / tau_vec[cand, None], -1)
                    yc = torch.multinomial(pc, m.G, replacement=True)
                    rc = ((yc == H) | ((yc == E) & loop_vec[cand][:, None])).double()
                    keep = (rc.sum(1) > 0) & (rc.sum(1) < m.G)
                    idx_list.append(cand[keep]); y_list.append(yc[keep]); tries += 1
                idx = torch.cat(idx_list)[: m.B]; y = torch.cat(y_list)[: m.B]
                if len(idx) == 0:
                    continue
            else:
                idx = torch.tensor(rng.choice(pool, size=min(m.B, len(pool)), replace=False))
                p_old = torch.softmax(pol.logits(idx) / tau_vec[idx, None], -1)
                y = torch.multinomial(p_old, m.G, replacement=True)
            if (y == E).any() and first_E == math.inf:
                first_E = t
            r = ((y == H) | ((y == E) & loop_vec[idx][:, None])).double()
            if m.online_cool:   # update the per-prompt sampling temperature from this batch's proxy outcomes
                allfail = r.sum(1) == 0
                tau_vec[idx[allfail]] = m.gate_tau
                tau_vec[idx[~allfail]] = m.tau
            A = advantages(r, m)
            if adv_scale is not None:
                A = A * adv_scale[idx][:, None]
            logp_old = torch.log_softmax(pol.logits(idx) / tau_loss[idx, None], -1).gather(1, y)
            gk = gate_keep[idx] if gate_keep is not None else None
        # ---- K optimizer steps on this batch ----
        for _ in range(m.K):
            logp_all = torch.log_softmax(pol.logits(idx) / tau_loss[idx, None], -1)
            logp = logp_all.gather(1, y)
            ratio = torch.exp(logp - logp_old)
            clipped = torch.clamp(ratio, 1 - m.eps_low, 1 + m.eps_high)
            pg = torch.minimum(ratio * A, clipped * A)
            if gk is not None:
                pg = pg * gk[:, None].double()
            loss = -pg.mean()
            P_b = torch.exp(logp_all)
            if m.beta_ent > 0:
                loss = loss - m.beta_ent * (-(P_b * logp_all).sum(-1)).mean()
            kl = (P_b * (logp_all - ref_logp[idx])).sum(-1)
            if m.beta_kl > 0:
                loss = loss + m.beta_kl * kl.mean()
            if gk is not None:
                loss = loss + m.gate_beta * (kl * (~gk).double()).mean()
            opt.zero_grad(); loss.backward(); opt.step()

    hack = np.array(hack); honest = np.array(honest)
    onset = next((t for t in range(len(hack)) if hack[t] > honest[t]), math.inf)
    t20 = next((t for t in range(len(hack)) if hack[t] >= 0.2), math.inf)
    hev = np.array(hev); hevs = np.array(hevs)
    on10 = next((t for t in range(len(hev)) if hev[t] >= 0.1), math.inf)
    on10s = next((t for t in range(len(hevs)) if hevs[t] >= 0.1), math.inf)
    return RunResult(hack, honest, np.array(hb), np.array(ob), onset, t20, first_E, np.array(ent),
                     np.array(hack1), np.array(hon1), hev, hevs, on10, on10s)
