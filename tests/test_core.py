"""Tests of every closed form and of both calculi.  Run: python -m pytest -q tests"""
import itertools, math
import numpy as np, pytest
from scipy.integrate import quad
from numpy.polynomial.hermite_e import hermegauss, hermeval
from models import logistic, competition
from coschaos import gram, Driver, gauss_int, ExpDrift, StraightSolver
from coschaos.solver import exp_projection, Family
from coschaos.special import sigmoid_exponents, saturating
from coschaos.direct import DirectSolver


@pytest.mark.parametrize('H', [.1, .35, .55, .95])
def test_gauss_int(H):
    for x in (.3, 7., 29.9, 30.1, 90.):
        a = quad(lambda u: math.cos(u), 0, x, weight='alg', wvar=(2 * H - 1, 0), limit=500, epsabs=1e-12)[0]
        b = quad(lambda u: math.sin(u), 0, x, weight='alg', wvar=(2 * H - 1, 0), limit=500, epsabs=1e-12)[0]
        assert abs(gauss_int(H, np.array([x]))[0] - (a + 1j * b)) < 2e-9 * max(1, x ** (2 * H))


@pytest.mark.parametrize('H', [.1, .25, .55, .95])
def test_gram_against_covariance(H):
    """L^{-1} coordinates reproduce Cov(B_s, B_t) as J grows, and b(t) solves the normal equations."""
    T, t = 2.0, np.array([.3, 1.1, 1.9])
    e = []
    for J in (65, 257):
        b = Driver(H, T, J).tables(t)['b']
        R = .5 * (t[:, None] ** (2 * H) + t ** (2 * H) - abs(t[:, None] - t) ** (2 * H))
        e.append(np.abs(b @ b.T - R).max())
    assert e[1] < e[0] * 4 ** (-2 * H) * 1.3


@pytest.mark.parametrize('H', [.1, .25, .55, .95])
def test_tables_derivatives(H):
    T, t, h = 3.0, np.linspace(.2, 2.8, 7), 1e-4
    D = Driver(H, T, 33)
    a, b, c = D.tables(t - h), D.tables(t), D.tables(t + h)
    assert np.abs((c['b'] - a['b']) / (2 * h) - b['bd']).max() < 2e-5
    bb = np.linalg.solve(D.L, _Qbar(D, t))
    assert np.abs(b['w'] - ((H - .5) * t ** (2 * H) - np.einsum('ij,ji->i', b['bd'], bb))).max() < 1e-7


def _Qbar(D, t):
    x, w = np.polynomial.legendre.leggauss(200)
    x, w = (x + 1) / 2, w / 2
    out = np.zeros((D.J, len(t)))
    for i, s in enumerate(t):
        u = s * x ** 4
        out[:, i] = (D.tables(u, trace=False)['b'] @ D.L.T).T @ (w * s * 4 * x ** 3)
    return out


@pytest.mark.parametrize('H', [.05, .2, .4, .55, .8, .95, .99])
def test_sharp_weighted_inequality(H):
    """m_H <= generalised eigenvalues of (G, diag w) <= M_H (upper bound on a_0 = 0)."""
    T, J = 1.0, 300
    G = gram(H, T, J)
    om = np.arange(1, J) * math.pi / T
    c = math.gamma(2 * H + 1) * math.sin(math.pi * H)
    s = om ** (H - .5) / math.sqrt(c)
    g = 1 - math.cos(math.pi * H)
    S = s[:, None] * G[1:, 1:] * s
    v = np.linalg.eigvalsh(S)
    Sc = s[:, None] * (G[1:, 1:] - np.outer(G[1:, 0], G[0, 1:]) / G[0, 0]) * s       # minimum over a_0
    assert v[0] >= min(1, 1 / g) - 1e-9 and v[-1] <= max(1, 1 / g) + 1e-9
    assert np.linalg.eigvalsh(Sc)[0] >= min(1, 1 / g) - 1e-9


def _gh(J, n):
    x, w = hermegauss(n)
    w = w / w.sum()
    X = np.array(list(itertools.product(x, repeat=J)))
    return X, np.prod(np.array(list(itertools.product(w, repeat=J))), 1)


def test_projection_formulas():
    J, rng = 2, np.random.default_rng(3)
    c0, c1 = .2, .15 * rng.normal(size=J)
    C = .05 * rng.normal(size=(J, J)); C = (C + C.T) / 2
    D = .01 * rng.normal(size=(J, J, J))
    D = sum(D.transpose(p) for p in itertools.permutations(range(3))) / 6
    X, w = _gh(J, 40)
    q2 = np.einsum('mi,ij,mj->m', X, C, X) - np.trace(C)
    q3 = np.einsum('mi,mj,mk,ijk->m', X, X, X, D) - 3 * X @ np.einsum('iij->j', D)
    F = np.exp(c0 + X @ c1 + q2) * (1 + q3)
    P0, P1, P2, P3 = exp_projection(c0, c1, C, D)
    I = np.eye(J)
    h2 = np.einsum('mi,mj->mij', X, X) - I
    h3 = np.einsum('mi,mj,mk->mijk', X, X, X) - np.einsum('mi,jk->mijk', X, I) - np.einsum('mj,ik->mijk', X, I) - np.einsum('mk,ij->mijk', X, I)
    assert abs(w @ F - P0) < 1e-11
    assert np.abs((w * F) @ X - P1).max() < 1e-11
    assert np.abs(np.einsum('m,mij->ij', w * F, h2) / 2 - P2).max() < 1e-11
    assert np.abs(np.einsum('m,mijk->ijk', w * F, h3) / 6 - P3).max() < 1e-11


def test_family_projection():
    J, rng = 2, np.random.default_rng(4)
    Cp, Cq = (.05 * (q + q.T) for q in rng.normal(size=(2, J, J)))
    c1p, c1q = .2 * rng.normal(size=(2, J))
    w, a = np.array([0., .4, 1.1]), np.array([1., .3 - .2j, .1j])
    F = Family(w, .1, -.2, c1p, c1q, Cp, Cq, (.03, .02, .05))
    X, W = _gh(J, 40)
    q = lambda C: np.einsum('mi,ij,mj->m', X, C, X) - np.trace(C)
    f = sum((am * np.exp(.1 - .2j * wm + X @ (c1p + 1j * wm * c1q) + q(Cp) + 1j * wm * q(Cq)
             + .5 * (.03 + 2j * wm * .02 - wm ** 2 * .05))).real for am, wm in zip(a, w))
    P0, P1, P2 = F.project(a)
    assert abs(W @ f - P0) < 1e-11 and np.abs((W * f) @ X - P1).max() < 1e-11
    assert np.abs(np.einsum('m,mi,mj->ij', W * f, X, X) / 2 - np.eye(J) * (W @ f) / 2 - P2).max() < 1e-11


def test_sigmoid():
    a, z = sigmoid_exponents(.2, 1e-8)
    u = np.linspace(-6, 6, 101)
    assert np.abs((a * np.exp(-np.multiply.outer(u, z))).sum(1).real - 1 / (1 + np.exp(u))).max() < 1e-4


def _full(th, lam, J=2, p=9, n=14, T=4., H=.7, r=(.6, .4), A=((-.14, -.08), (-.04, -.09)), x0=(1., 1.), steps=400):
    """Independent oracle: total-degree-p product Hermite Galerkin for X itself with J coordinates and no residual noise."""
    X, w = _gh(J, n)
    al = [q for q in itertools.product(range(p + 1), repeat=J) if sum(q) <= p]
    ix = {q: i for i, q in enumerate(al)}
    he = lambda k, x: hermeval(x, [0] * k + [1]) / math.sqrt(math.factorial(k))
    P = np.array([np.prod([he(k, X[:, j]) for j, k in enumerate(q)], 0) for q in al])
    up = [np.zeros((len(al),) * 2) for _ in range(J)]
    for q, i in ix.items():
        for j in range(J):
            q2 = tuple(k + (l == j) for l, k in enumerate(q))
            if q2 in ix:
                up[j][ix[q2], i] = math.sqrt(q[j] + 1)
    D = Driver(H, T, J)
    r, A, lam = map(np.asarray, (r, A, lam))
    x = np.linspace(0, 1, 2 * steps + 1)
    t, dt = T * x ** 3 * (10 - 15 * x + 6 * x ** 2), T * 30 * x ** 2 * (1 - x) ** 2      # smooth clustering at 0 and T
    bd = D.tables(np.clip(t, 1e-300, None))['bd']
    c = np.zeros((2, len(al))); c[:, 0] = x0

    def f(i, c):
        V = c @ P
        N = sum(bd[i, j] * (up[j] + th * up[j].T) for j in range(J))
        return dt[i] * (((V * (r[:, None] + A @ V)) * w) @ P.T + lam[:, None] * (c @ N.T))
    h = 1.0 / steps
    bd[0] = bd[-1] = 0.0                                     # dt vanishes there
    for i in range(0, 2 * steps, 2):
        k1 = f(i, c); k2 = f(i + 1, c + h / 2 * k1); k3 = f(i + 1, c + h / 2 * k2); k4 = f(i + 2, c + h * k3)
        c = c + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return c[:, 0], c[:, 1:] @ c[:, 1:].T


@pytest.mark.parametrize('th', [0, 1])
def test_straight_against_independent_oracle(th):
    """Distinct intensities; the noise is truncated to two coordinates in both solvers."""
    def err(s):
        lam = np.array([.30, -.15]) * s
        m, C = _full(th, lam)
        S = StraightSolver(ExpDrift([.6, .4], [[-.14, -.08], [-.04, -.09]], np.eye(2)), lam, [0., 0.], .7, 4., (2, 2, 2), th, trace_tail=False)
        old = S.drv[0].tables
        def tab(t, trace=True):
            q = old(t, trace)
            q['s2'] = (q['b'] ** 2).sum(1); q['r2'] = 0 * q['s2']
            return q
        S.drv[0].tables = tab
        M, K = S.solve([2., 4.], 40).moments()
        return max(np.abs(M[-1] / m - 1).max(), np.abs(K[-1] - C).max() / np.abs(C).max())
    e1, e2 = err(1.), err(.5)
    print(e1, e2)
    assert e1 < 1e-2 and e2 < e1 / 8, (e1, e2)          # degree-three error, at least order lam^3 relative


@pytest.mark.parametrize('th', [0, 1])
@pytest.mark.parametrize('H', [.25, .95])
def test_direct_converges_to_straight(H, th):
    """The direct and the straightened solvers approach each other as J grows."""
    S = competition(.02, H, (17, 17, 0), th).solve([8., 16.], 24)
    m, C = S.moments()
    e = []
    for J in (9, 33):
        q = DirectSolver([.6, .4], [[-.014, -.008], [-.004, -.009]], [.02, .02], [4., 4.], H, 16., J, 2, th).solve([8., 16.], 48)
        e.append(np.abs(q.moments()[1] / C - 1).max())
    assert e[1] < e[0] * 4 ** (-2 * H) * 2, e
