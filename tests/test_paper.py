"""Tests of the statements of the paper: barrier, weight formula, saturating drift, control variate, stopping rule, quoted numbers."""
import json, math, os, subprocess, sys
import numpy as np, pytest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'experiments'))
from common import LOG, LV, straight, run_rqmc, PathSampler, integrate, exp_stats
from e5_saturating import predator, P
from coschaos import gram, Driver, NotIntegrable


def tail(H, T, J, t, K=200000):
    k = np.arange(J, K)
    c = math.gamma(2 * H + 1) * math.sin(math.pi * H)
    return 2 * c * T ** (2 * H) / math.pi ** (1 + 2 * H) * (k ** (-1 - 2 * H) * np.sin(k * math.pi * t / T) ** 2).sum()


@pytest.mark.parametrize('H', [.1, .3, .5, .75, .95])
def test_barrier(H):
    """Geometric fBm: the variance that no function of J modes can represent is at least mu^- q^2 R_J, q = lam E[X_t], at every J."""
    T, t, lam = 2., np.array([.4, 1.3]), .3
    mu = min(1, 1 / (1 - math.cos(math.pi * H)))
    for J in (3, 17, 65):
        r2 = Driver(H, T, J).tables(t, trace=False)['r2']
        lost = np.exp(lam ** 2 * t ** (2 * H)) * (1 - np.exp(-lam ** 2 * r2))         # E|X - E[X|xi]|^2 for the WIS solution, E[X] = 1
        low = np.array([mu * lam ** 2 * tail(H, T, J, s) for s in t])
        assert (lost >= low * (1 - 1e-6)).all() and (r2 <= max(1, 1 / (1 - math.cos(math.pi * H))) * low / mu / lam ** 2 * (1 + 1e-3) + 1e-12).all()


@pytest.mark.parametrize('name,H', [(LOG, .25), (LV, .75)])
def test_weight_formula(name, H):
    """One integration under the weight of the corollary reproduces the WIS moments of the solver at all output times."""
    s = straight(name, .05, H, (33, 17, 9)).solve(name['T'] * np.arange(1, 9) / 8, 8).moments()
    m, C, sm, sC = run_rqmc(name, .05, H, 128, 12, range(4))
    v = np.sqrt(np.einsum('qii->qi', s[1]))
    assert np.abs(m / s[0] - 1).max() < 3e-4 and (np.abs(C - s[1]) / (v[:, :, None] * v[:, None])).max() < .015


def test_predator_prey_against_sampling():
    to = P['T'] * np.arange(1, 9) / 8
    s = predator(.025, (17, 17, 0)).solve(to, 8)
    m, C = s.moments()
    ps = PathSampler(P['H'], P['T'], 128); idx = np.rint(to / P['T'] * 128).astype(int); R = []
    for sd in range(4):
        _, B = ps(12, sd); S = integrate(s.f, s.g, s.s0, P['H'], P['T'], B, idx); R.append([exp_stats(S[i])[1] for i in idx])
    v = np.sqrt(np.einsum('qii->qi', C))
    assert (np.abs(np.mean(R, 0) - C) / (v[:, :, None] * v[:, None])).max() < .015


def test_stopping_rule():
    to = P['T'] * np.arange(1, 9) / 8
    predator(.22, (17, 17, 0)).solve(to, 8)
    with pytest.raises(NotIntegrable):
        predator(.23, (17, 17, 0)).solve(to, 8)


def test_gram_is_brownian_identity_and_contract():
    G = gram(.5, 1.7, 40)
    assert np.abs(G - np.eye(40)).max() < 1e-12
    for H in (.6, .9):                                   # factors 1/2 and 1 for H >= 1/2, used by the companion paper
        G = gram(H, 1., 60); k = np.arange(1, 60)
        w = math.gamma(2 * H + 1) * math.sin(math.pi * H) * (k * math.pi) ** (1 - 2 * H)
        e = np.linalg.eigvalsh(G[1:, 1:] / np.sqrt(np.outer(w, w)))
        assert .5 <= e[0] and e[-1] <= 1 + 1e-12


def test_quoted_numbers():
    """Every number of the text is recomputed from the stored results, with the assertions of make_numbers.py."""
    old = json.load(open(os.path.join(HERE, '..', 'results', 'numbers.json')))
    subprocess.run([sys.executable, 'make_numbers.py'], cwd=os.path.join(HERE, '..', 'experiments'), check=True, stdout=subprocess.DEVNULL)
    assert json.load(open(os.path.join(HERE, '..', 'results', 'numbers.json'))) == old
