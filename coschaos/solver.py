"""Straightened Galerkin solver.

State  X_i = exp(S_i) (geometric noise) or X_i = S_i (additive noise), with
    S_i(t) = sum_k g_ik B^k(t) - (1-theta) tau_i(t)/2 + W_i(t),
    W_i' = f_i(S) - (1-theta) sum_k g_ik <D^k W_i, delta_t>      (geometric components),
    f_i(s) = r_i + sum_l Lin_il s_l + sum_m A_im exp(K_m . s),
theta = 0: Wick-Ito-Skorohod, theta = 1: Young/Stratonovich.  W_i is a polynomial chaos of degree <= 3 with
J1 >= J2 >= J3 modes per driver in degrees 1, 2 and 3.  All projections are in closed form.
"""
import math
import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dpotrf, dpotri
from .noise import Driver


class NotIntegrable(RuntimeError):
    """exp of the quadratic part has no mean: the degree-two approximation has left its admissible set."""


class ExpDrift:
    """f(s) = r + Lin s + sum_q A_q exp(K_q . s) + sum_families Re sum_m a_m exp((p + i w_m q) . s).

    A family is (p, q, w, a) with p, q of shape (d,), w of shape (M,), a of shape (d, M), complex."""

    def __init__(self, r, A=None, K=None, Lin=None, exact=None, families=()):
        d = len(np.atleast_1d(np.asarray(r, float)))
        if K is None:
            A, K = np.zeros((d, 0)), np.zeros((0, d))
        self.families = [(np.asarray(p, float), np.asarray(q, float), np.asarray(w, float),
                          np.atleast_2d(np.asarray(a, complex))) for p, q, w, a in families]
        self.exact = exact                     # optional closed form of f, used on sampled paths
        self.r = np.atleast_1d(np.asarray(r, float))
        self.A = np.atleast_2d(np.asarray(A))
        self.K = np.atleast_2d(np.asarray(K))
        self.d = len(self.r)
        self.Lin = None if Lin is None else np.atleast_2d(np.asarray(Lin, float))

    def __call__(self, S):
        """Evaluate f on an array (..., d)."""
        if self.exact is not None:
            return self.exact(S)
        out = self.r + np.real(np.exp(S @ self.K.T) @ self.A.T)
        for p, q, w, a in self.families:
            out = out + np.real(np.exp((S @ p)[..., None] + 1j * (S @ q)[..., None] * w) @ a.T)
        return out if self.Lin is None else out + S @ self.Lin.T


def _inv(C, cplx=False):
    """Sigma = (I - 2C)^{-1} and log det Sigma."""
    n = C.shape[0]
    if n == 0:
        return C, 0.0
    M = -2.0 * C
    M.flat[::n + 1] += 1.0
    c, info = dpotrf(M, lower=1)
    if info:
        raise NotIntegrable('I - 2C is not positive definite')
    ld = -2.0 * np.log(np.diagonal(c)).sum()
    S = dpotri(c, lower=1)[0]
    il = np.tril(S, -1)
    return il + il.T + np.diag(np.diagonal(S)), ld


class Family:
    """All terms exp((p + i w_m q).S) of one family from a single Cholesky factorisation and one symmetric
    eigendecomposition:  I - 2 C_p = R R^T,  R^{-1} C_q R^{-T} = V diag(l) V^T,  W = R^{-T} V,
    Sigma_m = W diag(1/(1 - 2 i w_m l)) W^T;  all square-root branches are principal."""

    def __init__(self, w, c0p, c0q, c1p, c1q, Cp, Cq, var):
        n = self.n = Cp.shape[0]
        ex = c0p - np.trace(Cp) + 1j * w * (c0q - np.trace(Cq)) + 0.5 * (var[0] + 2j * w * var[1] - w * w * var[2])
        tp, tq = c1p[n:], c1q[n:]
        ex += 0.5 * (tp @ tp + 2j * w * (tp @ tq) - w * w * (tq @ tq))
        self.mu = np.empty((len(w), len(c1p)), complex)
        self.mu[:, n:] = tp + 1j * np.multiply.outer(w, tq)
        if n:
            M = -2.0 * Cp
            M.flat[::n + 1] += 1.0
            R, info = dpotrf(M, lower=1, clean=1)
            if info:
                raise NotIntegrable('I - 2C is not positive definite')
            Y = solve_triangular(R, Cq, lower=True, check_finite=False)
            Y = solve_triangular(R, Y.T, lower=True, check_finite=False)
            l, V = np.linalg.eigh(0.5 * (Y + Y.T))
            self.W = solve_triangular(R, V, lower=True, trans='T', check_finite=False)
            den = 1.0 - 2j * np.multiply.outer(w, l)
            self.D = 1.0 / den
            h = c1p[:n] @ self.W + 1j * np.multiply.outer(w, c1q[:n] @ self.W)
            self.hD = h * self.D
            self.mu[:, :n] = self.hD @ self.W.T
            ex += -np.log(np.diagonal(R)).sum() - 0.5 * np.log(den).sum(1) + 0.5 * (h * self.hD).sum(1)
        self.Z = np.exp(ex)

    def project(self, a):
        """Re of the degree 0, 1, 2 projections of sum_m a_m exp(...)."""
        n, z = self.n, a * self.Z
        P1 = np.real(z @ self.mu)
        if not n:
            return z.sum().real, P1, np.zeros((0, 0))
        T = np.real((self.hD * z[:, None]).T @ self.hD)
        T.flat[::n + 1] += np.real(z @ self.D)
        P2 = 0.5 * self.W @ T @ self.W.T
        P2.flat[::n + 1] -= 0.5 * z.sum().real
        return z.sum().real, P1, P2


def _sym3(u, M):
    X = np.multiply.outer(u, M)
    return (X + X.transpose(1, 0, 2) + X.transpose(2, 1, 0)) / 3.0


def exp_projection(c0, c1, C, D, mean_only=False):
    """Chaos coefficients (degree <= 3) of e^{S2}(1+S3), S2 = c0 + c1.xi + :xi C xi:, S3 = :D xi^3:."""
    J2, J3 = C.shape[0], D.shape[0]
    Sg, ld = _inv(C)
    mu = c1.copy()
    mu[:J2] = Sg @ c1[:J2]
    Z = np.exp(c0 - np.trace(C) + 0.5 * ld + 0.5 * (c1 @ mu))
    m2 = mu[:J2]
    Dl = Sg.copy()
    Dl.flat[::J2 + 1] -= 1.0
    if J3 == 0:
        return (Z,) if mean_only else (Z, Z * mu, 0.5 * Z * (np.multiply.outer(m2, m2) + Dl), D)
    m3 = m2[:J3]
    Dm = D @ m3
    Dmm = Dm @ m3
    dD = D.reshape(J3, -1) @ Dl[:J3, :J3].ravel()
    a = 1.0 + Dmm @ m3 + 3.0 * (dD @ m3)
    if mean_only:
        return (Z * a,)
    S3 = Sg[:J3]
    q1 = 3.0 * (Dmm + dD) @ S3
    q2 = 3.0 * S3.T @ Dm @ S3
    S33 = S3[:, :J3]
    q3 = (D.reshape(-1, J3) @ S33).reshape(J3, J3, J3)
    q3 = (q3.transpose(0, 2, 1).reshape(-1, J3) @ S33).reshape(J3, J3, J3)
    q3 = (q3.transpose(2, 1, 0).reshape(-1, J3) @ S33).reshape(J3, J3, J3)
    P1 = a * mu
    P1[:J2] += q1
    h2 = 0.5 * (np.multiply.outer(m2, m2) + Dl)
    mq = 0.5 * np.multiply.outer(m2, q1)
    P2 = a * h2 + mq + mq.T + q2
    mm = np.multiply.outer(m3, m3)
    P3 = (a / 6.0) * (np.multiply.outer(m3, mm) + 3.0 * _sym3(m3, Dl[:J3, :J3])) \
        + _sym3(q1[:J3], h2[:J3, :J3]) + _sym3(m3, q2[:J3, :J3]) + q3
    return Z * a, Z * P1, Z * P2, Z * P3


class StraightSolver:
    def __init__(self, drift, g, s0, H, T, J=(17, 17, 0), theta=0, geometric=None, trace_tail=True):
        """g: (d,) or (d, m) noise intensities; H: scalar or m Hurst indices; geometric: mask of components
        with multiplicative noise (default: all)."""
        self.f, self.theta, self.T = drift, float(theta), float(T)
        Hs = np.atleast_1d(np.asarray(H, float))
        self.g = np.asarray(g, float).reshape(drift.d, len(Hs))
        self.m, self.d = len(Hs), drift.d
        self.s0 = np.atleast_1d(np.asarray(s0, float))
        self.J = tuple(int(j) for j in J)
        self.geo = np.ones(self.d, bool) if geometric is None else np.asarray(geometric, bool)
        self.tail = trace_tail
        self.drv = [Driver(h, T, self.J[0]) for h in Hs]
        n1, n2, n3 = (j * self.m for j in self.J)
        self.n = (n1, n2, n3)
        self.cut = np.cumsum([0, self.d, self.d * n1, self.d * n2 ** 2, self.d * n3 ** 3])
        self.active = bool(self.theta != 1 and self.geo.any())
        # g entering the trace and the Wick correction (geometric components only)
        self.gt = (1 - self.theta) * np.where(self.geo[:, None], self.g, 0.0)

    # -- state layout ------------------------------------------------------------------------------------
    def split(self, y):
        c, (n1, n2, n3), d = self.cut, self.n, self.d
        return y[:d], y[c[1]:c[2]].reshape(d, n1), y[c[2]:c[3]].reshape(d, n2, n2), y[c[3]:c[4]].reshape(d, n3, n3, n3)

    def prepare(self, t):
        m, n1 = self.m, self.n[0]
        tb = [q.tables(t, trace=self.active) for q in self.drv]
        nt = len(t)
        self.t = np.asarray(t, float)
        emb = lambda key: np.stack([self._embed(tb[k][key], k, nt) for k in range(m)], 1)   # (nt, m, n1)
        self.b = emb('b')
        self.r2 = np.stack([q['r2'] for q in tb], 1)
        self.s2 = np.stack([q['s2'] for q in tb], 1)
        if self.active:
            self.bd = emb('bd')
            self.w = np.stack([q['w'] for q in tb], 1) * self.tail
        self.kap = -0.5 * self.s2 @ (self.gt * self.g).T                                     # (nt, d)
        self.gb = np.einsum('ik,tkn->tin', self.g, self.b)                                   # (nt, d, n1)

    def _embed(self, B, k, nt):
        out = np.zeros((nt, self.n[0]))
        out[:, k::self.m] = B
        return out

    # -- right-hand side ---------------------------------------------------------------------------------
    def rhs(self, i, y, out):
        f, d, (n1, n2, n3) = self.f, self.d, self.n
        c0, c1, C, D = self.split(y)
        out[:] = 0.0
        o = self.split(out)
        s0 = c0 + self.kap[i]
        s1 = c1 + self.gb[i]
        o[0][:] = f.r
        act = self.active
        F = [[np.zeros(q.shape[1:]) for q in o] for _ in range(d)] if act else None
        w = self.w[i] if act else None
        if f.Lin is not None:
            o[0][:] += f.Lin @ s0
            o[1][:] += f.Lin @ s1
            if n2:
                o[2][:] += np.tensordot(f.Lin, C, 1)
            if n3:
                o[3][:] += np.tensordot(f.Lin, D, 1)
            if act:
                fb = f.Lin @ self.g                                                           # d f_i / d B^k
                for a in range(d):
                    F[a][0] = F[a][0] + (self.gt[a] * w * fb[a]).sum()
        for q in range(f.K.shape[0]):
            k = f.K[q]
            kg = k @ self.g
            P = exp_projection(k @ s0 + 0.5 * (kg * kg) @ self.r2[i], k @ s1,
                               np.tensordot(k, C, 1), np.tensordot(k, D, 1))
            for a in range(d):
                A = f.A[a, q]
                if A == 0:
                    continue
                g_ = A * ((self.gt[a] * w) @ kg) if act else 0.0
                for u in range(4 if n3 else 3):
                    z = A * P[u]
                    o[u][a] += z
                    if act:
                        z = g_ * P[u]
                        F[a][u] = F[a][u] + z
        for p, q, om, A in f.families:
            if n3:
                raise NotImplementedError('oscillatory families are implemented for degree two')
            pg, qg, r2 = p @ self.g, q @ self.g, self.r2[i]
            fam = Family(om, p @ s0, q @ s0, p @ s1, q @ s1, np.tensordot(p, C, 1), np.tensordot(q, C, 1),
                         ((pg * pg) @ r2, (pg * qg) @ r2, (qg * qg) @ r2))
            for a in range(d):
                if not A[a].any():
                    continue
                P = fam.project(A[a])
                for u in range(3):
                    o[u][a] += P[u]
                if act and self.geo[a]:
                    gw = self.gt[a] * w
                    P = fam.project(A[a] * (gw @ pg + 1j * om * (gw @ qg)))
                    for u in range(3):
                        F[a][u] = F[a][u] + P[u]
        if act:
            for a in range(d):
                if not self.geo[a]:
                    continue
                v = self.gt[a] @ self.bd[i]
                o[0][a] -= v @ c1[a] + F[a][0]
                o[1][a] -= F[a][1]
                o[1][a, :n2] -= 2.0 * (C[a] @ v[:n2])
                o[2][a] -= F[a][2]
                if n3:
                    o[2][a, :n3, :n3] -= 3.0 * (D[a] @ v[:n3])
                    o[3][a] -= F[a][3]
        return out

    # -- time integration --------------------------------------------------------------------------------
    @staticmethod
    def grid(edges, ns, grade, T):
        """RK4 nodes on every interval, graded at t = 0 and t = T where the data behave like t^{2H}."""
        x = np.linspace(0, 1, 2 * ns + 1)
        t, w = [], []
        for q in range(len(edges) - 1):
            a, b = edges[q], edges[q + 1]
            first, last = q == 0, b >= T * (1 - 1e-13)
            if first and last:
                den = x ** grade + (1 - x) ** grade
                G, dG = x ** grade / den, grade * (x * (1 - x)) ** (grade - 1) / den ** 2
            elif first:
                G, dG = x ** grade, grade * x ** (grade - 1)
            elif last:
                G, dG = 1 - (1 - x) ** grade, grade * (1 - x) ** (grade - 1)
            else:
                G, dG = x, np.ones_like(x)
            t.append(a + (b - a) * G)
            w.append((b - a) * dG)
        return np.minimum(np.concatenate(t), T), np.concatenate(w)

    def solve(self, times, ns=8, grade=3.0, dense=False):
        times = np.asarray(times, float)
        t, w = self.grid(np.r_[0.0, times], ns, grade, self.T)
        self.prepare(t)
        self.times, self.ns, self.w_t = times, ns, w
        y = np.zeros(self.cut[-1])
        y[:self.d] = self.s0
        k = [np.empty_like(y) for _ in range(4)]
        h = 1.0 / ns
        self.idx, self.Y, self.dense = [], [], ([(0, y.copy())] if dense else None)

        def R(i, y, o):
            if w[i] > 0:
                self.rhs(i, y, o)
                o *= w[i]
            else:
                o[:] = 0.0
        p = 0
        for _ in times:
            for _ in range(ns):
                R(p, y, k[0])
                R(p + 1, y + 0.5 * h * k[0], k[1])
                R(p + 1, y + 0.5 * h * k[1], k[2])
                R(p + 2, y + h * k[2], k[3])
                y = y + (h / 6) * (k[0] + 2 * (k[1] + k[2]) + k[3])
                p += 2
                if dense:
                    self.dense.append((p, y.copy()))
            self.idx.append(p)
            self.Y.append(y.copy())
            p += 1
        return self

    # -- outputs -----------------------------------------------------------------------------------------
    def exp_moment(self, q, k):
        """E[exp(k . S(t_q))] in closed form."""
        i = self.idx[q]
        c0, c1, C, D = self.split(self.Y[q])
        k = np.asarray(k, float)
        kg = k @ self.g
        return float(exp_projection(k @ (c0 + self.kap[i]) + 0.5 * (kg * kg) @ self.r2[i], k @ (c1 + self.gb[i]),
                                    np.tensordot(k, C, 1), np.tensordot(k, D, 1), mean_only=True)[0])

    def moments(self):
        """Means and covariances of X = exp(S) at all output times."""
        d, e = self.d, np.eye(self.d)
        nq = len(self.Y)
        m = np.array([[self.exp_moment(q, e[i]) for i in range(d)] for q in range(nq)])
        c = np.empty((nq, d, d))
        for q in range(nq):
            for i in range(d):
                for j in range(i, d):
                    c[q, i, j] = c[q, j, i] = self.exp_moment(q, e[i] + e[j]) - m[q, i] * m[q, j]
        return m, c

    def state_moments(self):
        """Means and covariances of S itself (additive-noise models)."""
        ms, cs = [], []
        for q, y in enumerate(self.Y):
            c0, c1, C, D = self.split(y)
            i = self.idx[q]
            s1 = c1 + self.gb[i]
            ms.append(c0 + self.kap[i])
            cs.append(s1 @ s1.T + (self.g * self.r2[i]) @ self.g.T
                      + 2 * np.einsum('iab,jab->ij', C, C) + 6 * np.einsum('iabc,jabc->ij', D, D))
        return np.array(ms), np.array(cs)

    def sample(self, q, xi, eta):
        """S(t_q) on Gaussian inputs xi (M, n1) and residual inputs eta (M, m)."""
        i = self.idx[q]
        return self.on_path(q, xi, xi @ self.b[i].T + eta * np.sqrt(self.r2[i]))

    def on_path(self, q, xi, B):
        """S(t_q) from the coordinates xi (M, n1) and the driver values B (M, m) at t_q."""
        return self.poly(self.Y[q], xi) + self.kap[self.idx[q]] + B @ self.g.T

    def exp_on_path(self, q, xi, B, k):
        """exp(k.S) with the cubic part inserted to first order, i.e. the variable whose mean exp_moment returns."""
        y = self.Y[q].copy()
        if self.n[2]:
            y[self.cut[3]:] = 0.0
        S2 = (self.poly(y, xi) + self.kap[self.idx[q]] + B @ self.g.T) @ k
        if not self.n[2]:
            return np.exp(S2)
        return np.exp(S2) * (1.0 + (self.poly(self.Y[q], xi) - self.poly(y, xi)) @ k)

    def poly(self, y, xi):
        """The random corrections W_i(xi) for the coefficient vector y."""
        c0, c1, C, D = self.split(y)
        S = c0 + xi @ c1.T
        n2, n3 = self.n[1], self.n[2]
        x2 = xi[:, :n2]
        for a in range(self.d):
            if n2:
                S[:, a] += np.einsum('ij,ij->i', x2 @ C[a], x2) - np.trace(C[a])
            if n3:
                x3 = xi[:, :n3]
                E = np.einsum('ij,jkl->ikl', x3, D[a])
                S[:, a] += np.einsum('ikl,ik,il->i', E, x3, x3) - 3 * x3 @ np.einsum('jkk->j', D[a])
        return S
