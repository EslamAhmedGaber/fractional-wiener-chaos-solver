"""Models, comparators and error measures shared by all experiments."""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import json, math, time
import numpy as np
from math import gamma as Gm
from scipy.fft import fft
from coschaos import ExpDrift, StraightSolver
from coschaos.special import saturating
from coschaos.direct import DirectSolver
from coschaos.sampler import PathSampler, integrate, exp_stats, reference

RES = os.path.join(HERE, '..', 'results')
LOG = dict(name='logistic', r=[.5], A=[[-.01]], x0=[.5], T=20.)
LV = dict(name='competition', r=[.6, .4], A=[[-.014, -.008], [-.004, -.009]], x0=[4., 4.], T=16.)
MODELS = dict(logistic=LOG, competition=LV)
HS = (.10, .25, .55, .75, .95)
Q = 8


def out_times(M, q=Q):
    return M['T'] * np.arange(1, q + 1) / q


def straight(M, lam, H, J, th=0, **k):
    d = len(M['r'])
    return StraightSolver(ExpDrift(M['r'], M['A'], np.eye(d)), np.broadcast_to(float(lam), (d,)) if np.isscalar(lam) else lam,
                          np.log(M['x0']), H, M['T'], J, th, **k)


def direct(M, lam, H, J, p, th=0):
    return DirectSolver(M['r'], M['A'], [lam] * len(M['r']), M['x0'], H, M['T'], J, p, th)


def errors(m, C, m0, C0):
    """Largest relative mean error and largest covariance error scaled by the reference variances, in percent."""
    s = np.sqrt(np.einsum('qii->qi', C0))
    return 100 * np.abs(m / m0 - 1).max(), 100 * (np.abs(C - C0) / (s[:, :, None] * s[:, None, :])).max()


def criterion(m, C, sC, m0, C0, sC0):
    """Observed error plus two combined standard errors."""
    s = np.sqrt(np.einsum('qii->qi', C0))
    return 100 * np.abs(m / m0 - 1).max(), 100 * ((np.abs(C - C0) + 2 * np.sqrt(sC ** 2 + sC0 ** 2)) / (s[:, :, None] * s[:, None, :])).max()


# ---------------------------------------------------------------- published path methods (ELS26 translation)
def fgn(H, n, M, rng, T):
    k = np.arange(n + 1.)
    g = .5 * ((k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))
    lam = np.clip(fft(np.r_[g, g[1:-1][::-1]]).real, 0, None)
    w = rng.standard_normal((M, 2 * n)) + 1j * rng.standard_normal((M, 2 * n))
    return fft(w * np.sqrt(lam / (2 * n)), axis=1).real[:, :n] * (T / n) ** H


def els_paths(M, lam, H, B, idx, scheme):
    """Translated random ODE of Erdogan-Lord-Schieven, one integration per output time; RK4 or explicit Euler."""
    r, A, T = np.array(M['r']), np.array(M['A']), M['T']
    n = B.shape[1] - 1
    h = T / n
    E = np.exp(lam * B)
    out = np.empty((len(idx), B.shape[0], len(r)))
    for q, m in enumerate(idx):
        tau, s = m * h, h * np.arange(m + 1)
        iJ = E[:, :m + 1] * np.exp(-.5 * lam ** 2 * (tau ** (2 * H) - (tau - s) ** (2 * H)))
        z = np.tile(np.array(M['x0']), (B.shape[0], 1))
        F = lambda z, i: z * (r + (z @ A.T) * iJ[:, i, None])
        if scheme == 'rk4':
            for i in range(0, m, 2):
                k1 = F(z, i); k2 = F(z + h * k1, i + 1); k3 = F(z + h * k2, i + 1); k4 = F(z + 2 * h * k3, i + 2)
                z = z + (h / 3) * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            for i in range(m):
                z = z + h * F(z, i)
        out[q] = z * iJ[:, m, None]
    return out


def bernoulli_paths(M, lam, H, B, idx):
    """Exact path formula of the logistic model after the same translation (Simpson's rule): the best case of the path method."""
    a, eps, y0, T = M['r'][0], -M['A'][0][0], M['x0'][0], M['T']
    h = T / (B.shape[1] - 1)
    E = np.exp(lam * B)
    out = np.empty((len(idx), B.shape[0], 1))
    for q, m in enumerate(idx):
        tau, u = m * h, m * h - h * np.arange(m + 1)
        w = np.full(m + 1, 2 * h / 3)
        w[1::2] = 4 * h / 3
        w[0] = w[-1] = h / 3
        k = np.exp(-a * u + .5 * lam ** 2 * u ** (2 * H)) * w
        out[q, :, 0] = E[:, m] / (math.exp(-a * tau + .5 * lam ** 2 * tau ** (2 * H)) / y0 + eps * (E[:, :m + 1] @ k))
    return out


def cv_moments(X, b, v, nb=32):
    """Means and covariances with the exact controls B and B^2 - v (slopes fitted on the opposite half), and standard errors."""
    M, d = X.shape
    k = M // nb
    X, b = X[:nb * k], b[:nb * k]
    Xb, bb = X.reshape(nb, k, d), b.reshape(nb, k)
    mb = Xb.mean(1)
    Z = Xb - mb[:, None]
    S = np.einsum('bki,bkj->bij', Z, Z) / (k - 1)
    cb, c2 = bb.mean(1), (bb ** 2).mean(1) - v
    half = [slice(0, nb // 2), slice(nb // 2, nb)]
    for a in (0, 1):
        o = half[1 - a]
        x, y = Xb[o].reshape(-1, d), bb[o].ravel()
        s1 = (x - x.mean(0)).T @ y / (len(y) * v)
        zz = x - x.mean(0)
        c = y ** 2 - v
        s2 = np.einsum('ki,kj,k->ij', zz, zz, c - c.mean()) / (len(y) * c.var())
        mb[half[a]] -= cb[half[a], None] * s1
        S[half[a]] -= c2[half[a], None, None] * s2
    return mb.mean(0), S.mean(0), mb.std(0, ddof=1) / math.sqrt(nb), S.std(0, ddof=1) / math.sqrt(nb)


def run_els(M, lam, H, n, N, scheme, seed, chunk=2 ** 12):
    T, d = M['T'], len(M['r'])
    idx = (np.arange(1, Q + 1) * n) // Q
    rng = np.random.default_rng(seed)
    X, b = np.empty((Q, N, d)), np.empty((Q, N))
    for c in range(0, N, chunk):
        B = np.column_stack((np.zeros(chunk), fgn(H, n, chunk, rng, T).cumsum(1)))
        X[:, c:c + chunk] = bernoulli_paths(M, lam, H, B, idx) if scheme == 'exact' else els_paths(M, lam, H, B, idx, scheme)
        b[:, c:c + chunk] = B[:, idx].T
    r = [cv_moments(X[q], b[q], (T * (q + 1) / Q) ** (2 * H)) for q in range(Q)]
    return [np.array(z) for z in zip(*r)]


# ---------------------------------------------------------------- our sampler: one integration for every output time
def tilted_cv(S, B, v, lam):
    """Moments of e^S under the weight exp(-lam B - lam^2 v/2), with the exact controls Bt and Bt^2 - v, Bt = B + lam v."""
    w = np.exp(-lam * B - .5 * lam ** 2 * v)
    w = w / w.sum()
    b = B + lam * v
    X = np.exp(S)
    m = w @ X
    Z = X - m
    P = (Z.T * w) @ Z
    C = np.column_stack((b, b * b - v))
    c = w @ C
    G = ((C - c).T * w) @ (C - c)
    d = X.shape[1]
    ZZ = np.einsum('ki,kj->kij', Z, Z).reshape(-1, d * d)
    s1 = np.linalg.solve(G, ((C - c).T * w) @ X)
    s2 = np.linalg.solve(G, ((C - c).T * w) @ ZZ)
    m2 = m - c @ s1
    return m2, P - (c @ s2).reshape(d, d) - np.outer(m2 - m, m2 - m)


def run_rqmc(M, lam, H, n, m, seeds, th=0, cv=True):
    """Randomised QMC (scrambled Sobol points in principal components) on the straightened random ODE."""
    T, d = M['T'], len(M['r'])
    idx = (np.arange(1, Q + 1) * n) // Q
    f = ExpDrift(M['r'], M['A'], np.eye(d))
    ps = PathSampler([H], T, n)
    a, c = np.empty((len(seeds), Q, d)), np.empty((len(seeds), Q, d, d))
    for i, s in enumerate(seeds):
        _, B = ps(m, s)
        St = integrate(f, [lam] * d, np.log(M['x0']), [H], T, B, idx, wick=(th == 0))
        for q, j in enumerate(idx):
            a[i, q], c[i, q] = tilted_cv(St[j], B[:, j, 0], ps.t[j] ** (2 * H), lam if th == 0 else 0.)
    k = math.sqrt(len(seeds))
    return a.mean(0), c.mean(0), a.std(0, ddof=1) / k, c.std(0, ddof=1) / k


# ---------------------------------------------------------------- first-order FWHE (Noor et al. 2023, Sec. 4.2)
def run_fwhe(lam, H, dt):
    y0, a, eps, T = .5, .5, .01, 20.
    N = int(round(T / dt))
    be = 2 * H - 1
    w = np.ones(N + 1)
    for j in range(1, N + 1):
        w[j] = w[j - 1] * (j - 1 + be) / j
    Y, Ph, g, GJ, F, V = (np.zeros(N + 1) for _ in range(6))
    Y[0], g[0] = y0, lam * y0
    GJ[0] = dt ** be * g[0]
    c = 2 * H * Gm(2 * H)
    for i in range(N):
        Y[i + 1] = Y[i] + dt * (a * Y[i] - eps * Y[i] ** 2 - eps * V[i])
        Ph[i + 1] = Ph[i] + dt * (a - 2 * eps * Y[i])
        g[i + 1] = lam * Y[i + 1] * math.exp(-Ph[i + 1])
        GJ[i + 1] = dt ** be * np.dot(w[:i + 2], g[i + 1::-1])
        F[i + 1] = F[i] + c * dt * .5 * (g[i] * GJ[i] + g[i + 1] * GJ[i + 1])
        V[i + 1] = math.exp(2 * Ph[i + 1]) * F[i + 1]
    i = (np.arange(1, Q + 1) * N) // Q
    return Y[i][:, None], V[i][:, None, None]


def median_time(fn, reps):
    ts, r = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        r = fn()
        ts.append(time.perf_counter() - t0)
    return r, float(np.median(ts)), ts


class Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        return super().default(o)


def save(name, obj):
    os.makedirs(RES, exist_ok=True)
    json.dump(obj, open(os.path.join(RES, name + '.json'), 'w'), indent=1, cls=Enc)


def load(name):
    return json.load(open(os.path.join(RES, name + '.json')))
