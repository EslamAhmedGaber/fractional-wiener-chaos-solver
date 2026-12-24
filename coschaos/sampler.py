"""Pathwise comparators and references for the same straightened equations.

sample_paths  : joint sample of the whitened coordinates xi and of every driver on a time grid
integrate     : U' = f(S) along each path (RK4 on double steps, or midpoint), one integration for all output times;
                Wick-Ito-Skorohod marginals follow from the Cameron-Martin weight exp(-lam B_t - lam^2 t^{2H}/2)
"""
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri


def fbm_cov(H, t):
    a = t[:, None]
    return 0.5 * (a ** (2 * H) + a.T ** (2 * H) - np.abs(a - a.T) ** (2 * H))


def _root(C):
    w, V = np.linalg.eigh(C)
    return (V * np.sqrt(np.maximum(w, 0)))[:, ::-1]


class PathSampler:
    """Precomputed factor for (xi, B(t_1..t_n)) of each driver; J=0 samples the drivers only."""

    def __init__(self, Hs, T, n, drivers=None):
        self.Hs, self.T, self.n = np.atleast_1d(np.asarray(Hs, float)), T, n
        self.t = np.linspace(0, T, n + 1)
        self.f = []
        for k, H in enumerate(self.Hs):
            C = fbm_cov(H, self.t[1:])
            b = drivers[k].tables(self.t[1:], trace=False)['b'] if drivers else np.zeros((n, 0))
            self.f.append((b, _root(C - b @ b.T)))
        self.J = self.f[0][0].shape[1]
        self.dim = len(self.Hs) * (self.J + n)

    def __call__(self, m, seed, mode='sobol'):
        if mode == 'sobol':
            u = qmc.Sobol(self.dim, scramble=True, seed=seed).random_base2(m)
            z = ndtri(np.clip(u, 1e-15, 1 - 1e-15))
        else:
            z = np.random.default_rng(seed).standard_normal((2 ** m, self.dim))
        q, J, n = len(self.Hs), self.J, self.n
        X = np.empty((2 ** m, q * J))
        B = np.zeros((2 ** m, n + 1, q))
        for k, (b, A) in enumerate(self.f):          # interleave the drivers, most important coordinates first
            zk = z[:, k::q]
            X[:, k::q] = zk[:, :J]
            B[:, 1:, k] = zk[:, :J] @ b.T + zk[:, J:] @ A.T
        return X, B


def integrate(f, g, s0, Hs, T, B, idx, wick=False, geometric=True, method='rk4'):
    """S at the grid indices idx, for the Young equation or for the shifted Wick path V = exp(lam B + lam^2 t^{2H}/2 + U)."""
    n = B.shape[1] - 1
    h = T / n
    t = np.linspace(0, T, n + 1)
    g = np.asarray(g, float).reshape(f.d, -1)
    N = B @ g.T
    if wick:
        N = N + 0.5 * (t[:, None] ** (2 * np.atleast_1d(Hs))) @ (g * g).T
    U = np.tile(np.asarray(s0, float), (B.shape[0], 1))
    out, idx = {}, set(int(i) for i in idx)
    F = lambda i, U: f(U + N[:, i])
    for i in range(0, n, 2):
        if method == 'rk4':
            k1 = F(i, U)
            k2 = F(i + 1, U + h * k1)
            k3 = F(i + 1, U + h * k2)
            k4 = F(i + 2, U + 2 * h * k3)
            U = U + (h / 3) * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            k1 = F(i, U)
            U = U + 2 * h * F(i + 1, U + h * k1)
        if i + 2 in idx:
            out[i + 2] = U + N[:, i + 2]
    return out


def wick_weight(lam, H, B, t):
    """Cameron-Martin weight for a common intensity lam (one driver)."""
    w = np.exp(-lam * B - 0.5 * lam ** 2 * t ** (2 * H))
    return w / w.mean()


def exp_stats(S, w=None):
    X = np.exp(S)
    w = np.ones(len(X)) / len(X) if w is None else w / w.sum()
    m = w @ X
    Z = X - m
    return m, (Z * w[:, None]).T @ Z


def reference(sol, m, seeds, n, mode='sobol', strides=(1,)):
    """Surrogate-controlled moments of e^S: exact moments of the chaos surrogate plus the sampled correction.
    One entry per time-grid stride (paired paths): mean, covariance and standard errors over independent scrambles.
    Requires the Young calculus, or the Wick calculus with one driver and a common intensity."""
    f, T = sol.f, sol.T
    Hs = np.array([q.H for q in sol.drv])
    wick = sol.active
    ps = PathSampler(Hs, T, n, sol.drv)
    idx = np.rint(sol.times / T * n).astype(int)
    d, e, nq = f.d, np.eye(f.d), len(idx)
    pairs = [(i, j) for i in range(d) for j in range(i, d)]
    keys = [e[i] for i in range(d)] + [e[i] + e[j] for i, j in pairs]
    ex = np.array([[sol.exp_moment(q, k) for k in keys] for q in range(nq)])
    res = np.empty((len(strides), len(seeds), nq, len(keys)))
    for a, s in enumerate(seeds):
        xi, B = ps(m, s, mode)
        paths = [integrate(f, sol.g, sol.s0, Hs, T, B[:, ::st], idx // st, wick) for st in strides]
        for q, i in enumerate(idx):
            if wick:                       # the surrogate is evaluated on the translated path
                lam, v = sol.g[0, 0], ps.t[i] ** (2 * Hs[0])
                w = np.exp(-lam * B[:, i, 0] - 0.5 * lam ** 2 * v)
                x, b = xi + lam * sol.b[sol.idx[q], 0], B[:, i] + lam * v
            else:
                w, x, b = 1.0, xi, B[:, i]
            for c, k in enumerate(keys):
                sur = sol.exp_on_path(q, x, b, k)
                for l, st in enumerate(strides):
                    res[l, a, q, c] = ex[q, c] + np.mean(w * (np.exp(paths[l][i // st] @ k) - sur))
    return [_collect(r, d, pairs) for r in res], res


def _collect(res, d, pairs):
    C = np.empty(res.shape[:2] + (d, d))
    for a, (i, j) in enumerate(pairs):
        C[:, :, i, j] = C[:, :, j, i] = res[:, :, d + a] - res[:, :, i] * res[:, :, j]
    M = res[:, :, :d]
    k = np.sqrt(max(len(res) - 1, 1))
    return M.mean(0), C.mean(0), M.std(0) / k, C.std(0) / k
