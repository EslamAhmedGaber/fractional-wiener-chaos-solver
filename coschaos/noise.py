"""Cosine coordinates of fractional Brownian motion on [0, T] for every 0 < H < 1.

h_0 = T^{-1/2}, h_k = sqrt(2/T) cos(k pi t/T);  Z_k = int h_k dB_H,  G = Cov(Z) = L L^T,  xi = L^{-1} Z.
Every quantity is an elementary combination of
    G_H(x) = int_0^x u^{2H-1} e^{iu} du,
evaluated by Gauss-Jacobi quadrature for x <= 30 and by its asymptotic series beyond.
"""
import math
import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import gamma, roots_jacobi

_JAC = {}
_X0 = 30.0


def gauss_int(H, x):
    """G_H(x) = int_0^x u^{2H-1} e^{iu} du for x >= 0 (vectorised, relative accuracy about 1e-13)."""
    x = np.asarray(x, float)
    out = np.empty(x.shape, complex)
    lo = x <= _X0
    if lo.any():
        key = round(H, 14)
        if key not in _JAC:
            v, w = roots_jacobi(48, 0.0, 2 * H - 1)
            _JAC[key] = ((v + 1) / 2, w / 2.0 ** (2 * H))
        v, w = _JAC[key]
        xl = x[lo]
        out[lo] = xl ** (2 * H) * (np.exp(1j * np.multiply.outer(xl, v)) @ w)
    hi = ~lo
    if hi.any():
        xh = x[hi]
        a = 2 * H - 1
        y = 1j / xh                       # int_x^inf u^a e^{iu} du = i x^a e^{ix} sum_n (a)_n^falling (i/x)^n
        c = np.ones(26)
        for n in range(1, 26):
            c[n] = c[n - 1] * (a - n + 1)
        s = np.full(xh.shape, c[-1], complex)
        for n in range(24, -1, -1):
            s = s * y + c[n]
        out[hi] = gamma(2 * H) * np.exp(1j * math.pi * H) - 1j * xh ** a * np.exp(1j * xh) * s
    return out


def gram(H, T, J):
    """Closed-form cosine Gram matrix (Proposition 1), 0 < H < 1."""
    if not 0 < H < 1:
        raise ValueError('need 0 < H < 1')
    k = np.arange(J, dtype=float)
    if abs(H - 0.5) < 1e-14:
        return np.eye(J)
    x = k * math.pi
    M = np.ones(J, complex)
    if J > 1:                              # M_H(x) = e^{ix} - i x^{1-2H} G_H(x)
        M[1:] = np.exp(1j * x[1:]) - 1j * x[1:] ** (1 - 2 * H) * gauss_int(H, x[1:])
    p, r = M.real, M.imag
    C = 2 * H * T ** (2 * H - 1)
    kr = k * r
    even = (np.add.outer(k, k) % 2 == 0)
    with np.errstate(all='ignore'):
        G = 2 * C / math.pi * (kr[None, :] - kr[:, None]) / (k[:, None] ** 2 - k[None, :] ** 2)
    G = np.where(even, G, 0.0)
    l = k[1:]
    g0 = np.where(l % 2 == 0, -math.sqrt(2) * C / math.pi * r[1:] / l, 0.0)
    G[0, 1:] = g0
    G[1:, 0] = g0
    G[np.arange(1, J), np.arange(1, J)] = C * (p[1:] - 2 * (1 - H) * r[1:] / x[1:])
    G[0, 0] = T ** (2 * H - 1)
    return G


class Driver:
    """One fractional Brownian motion with its whitened cosine coordinates."""

    def __init__(self, H, T, J):
        self.H, self.T, self.J = float(H), float(T), int(J)
        self.G = gram(H, T, J)
        self.L = np.linalg.cholesky(self.G)
        self.a = np.arange(J) * math.pi / T
        self.c = np.full(J, math.sqrt(2 / T))
        self.c[0] = 1 / math.sqrt(T)

    def _E(self, s):
        """int_0^s u^{2H-1} e^{i a_k u} du, shape (len(s), J)."""
        H = self.H
        out = np.empty((len(s), self.J), complex)
        out[:, 0] = s ** (2 * H) / (2 * H)
        if self.J > 1:
            a = self.a[1:]
            out[:, 1:] = a ** (-2 * H) * gauss_int(H, np.multiply.outer(s, a))
        return out

    def tables(self, t, trace=True):
        """b(t)=E[B_t xi], r2=Var(B_t|xi), and for the trace: b'(t), varpi(t) = exact minus resolved kink trace."""
        H, T, a, c = self.H, self.T, self.a, self.c
        t = np.asarray(t, float)
        E1T = self._E(np.array([T]))[0]
        Et, Er = self._E(t), self._E(np.maximum(T - t, 0.0))
        ph = np.exp(1j * np.multiply.outer(t, a))
        D = np.conj(Et) - Er
        sol = lambda M: solve_triangular(self.L, M.T, lower=True, check_finite=False).T
        b = sol(H * c * np.real(E1T + ph * D))
        s2 = t ** (2 * H)
        out = dict(t=t, b=b, s2=s2, r2=np.maximum(s2 - (b * b).sum(1), 0.0))
        if trace:
            sg = (-1.0) ** np.arange(self.J)
            tm, tl = np.maximum(t, 1e-280), np.maximum(T - t, 1e-280)
            bd = sol(H * c * (np.real(1j * a * ph * D) + (tm ** (2 * H - 1))[:, None] + (tl ** (2 * H - 1))[:, None] * sg))
            pw = (T ** (2 * H) - np.maximum(T - t, 0) ** (2 * H)) / (2 * H)
            with np.errstate(all='ignore'):
                ia = 1j * a
                I1 = (ph * np.conj(Et) - (s2 / (2 * H))[:, None]) / ia
                I2 = (ph * Er - E1T) / ia + np.exp(1j * a * T) * pw[:, None] / ia
                Q = H * c * np.real(E1T * t[:, None] + I1 - I2)
            q = 2 * H + 1
            Q[:, 0] = c[0] / 2 * (T ** (2 * H) * t + (t ** q + np.maximum(T - t, 0) ** q - T ** q) / q)
            out['bd'] = bd
            out['w'] = (H - 0.5) * s2 - (bd * sol(Q)).sum(1)
        return out
