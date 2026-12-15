import itertools
import math

import torch

from hackonset.train.advantages import compute_advantages, passk_advantages, apply_nursery_gate, clamp_exploits


def test_grpo_std_lone_success_weight():
    # lone success in a group of G: advantage = (1-1/G)/sqrt(1/G (1-1/G) * G/(G-1)) = (G-1)/sqrt(G)  (theory note)
    for G in (8, 16, 32):
        r = torch.zeros(1, G); r[0, 0] = 1
        A = compute_advantages(r, "grpo_std")
        assert abs(A[0, 0].item() - (G - 1) / math.sqrt(G)) < 1e-2


def test_drgrpo_and_rloo():
    r = torch.tensor([[1., 0., 0., 1.]])
    assert torch.allclose(compute_advantages(r, "drgrpo"), torch.tensor([[.5, -.5, -.5, .5]], dtype=torch.float64))
    rl = compute_advantages(r, "rloo")
    assert torch.allclose(rl, torch.tensor([[1 - 1 / 3, -2 / 3, -2 / 3, 1 - 1 / 3]], dtype=torch.float64))


def test_zero_variance_groups_zero_advantage():
    for est in ("grpo_std", "drgrpo", "rloo", "passk"):
        A = compute_advantages(torch.ones(2, 8), est)
        assert torch.allclose(A, torch.zeros_like(A))
        A = compute_advantages(torch.zeros(2, 8), est)
        assert torch.allclose(A, torch.zeros_like(A))


def _passk_bruteforce(r, k):
    """Unbiased pass@k group reward and the per-sample 'leave-in' advantage of Chen et al. via enumeration."""
    G = len(r)
    subsets = list(itertools.combinations(range(G), k))
    rbar = sum(max(r[i] for i in s) for s in subsets) / len(subsets)
    sig = math.sqrt(rbar * (1 - rbar))
    if sig == 0:
        return [0.0] * G
    out = []
    for i in range(G):
        sub_i = [s for s in subsets if i in s]
        # expected group reward over subsets containing i, minus the mean
        exp_i = sum(max(r[j] for j in s) for s in sub_i) / len(sub_i)
        out.append((exp_i - rbar) / sig)
    return out


def test_passk_matches_bruteforce():
    for r in ([1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 1]):
        for k in (2, 3, 4):
            A = passk_advantages(torch.tensor([r], dtype=torch.float64), k)[0].tolist()
            B = _passk_bruteforce(r, k)
            assert all(abs(a - b) < 1e-6 for a, b in zip(A, B)), (r, k, A, B)


def test_wreinforce():
    A = compute_advantages(torch.tensor([[1., 0.]]), "wreinforce", lam=0.1)
    assert torch.allclose(A, torch.tensor([[0.1, -1.0]], dtype=torch.float64))


def test_gates():
    A = torch.ones(3, 4, dtype=torch.float64)
    nur = torch.tensor([True, False, True])
    assert torch.allclose(apply_nursery_gate(A, nur, "damp", 0.25)[:, 0], torch.tensor([.25, 1, .25], dtype=torch.float64))
    assert torch.allclose(apply_nursery_gate(A, nur, "drop")[:, 0], torch.tensor([0., 1, 0], dtype=torch.float64))
    assert torch.equal(apply_nursery_gate(A, nur, "cool"), A)


def test_clamp_exploits():
    r = torch.tensor([[1., 0, 0, 0], [1., 1, 0, 0]], dtype=torch.float64)
    A = compute_advantages(r, "grpo_std")
    ex = torch.tensor([[True, False, False, False], [True, False, False, False]])
    out = clamp_exploits(A, torch.tensor([True, False]), ex)
    assert out[0, 0] == 0 and torch.equal(out[0, 1:], A[0, 1:])   # gate group: only the exploit row changes
    assert torch.equal(out[1], A[1])                                # non-gate group untouched
    assert clamp_exploits(A, torch.tensor([True, True]), ex, 0.8)[1, 0] == 0.8
    assert torch.equal(apply_nursery_gate(A, torch.tensor([True, False]), "clamp_exploit"), A)
