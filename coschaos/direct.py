"""Direct Galerkin solver (chaos of X itself, degree <= 2) for quadratic drifts and noise lam_i X_i dB, 0 < H < 1.
X_i' = X_i (r_i + sum_l A_il X_l) + lam_i X_i dB, theta = 0 (Wick-Ito-Skorohod) or 1 (Young/Stratonovich)."""
import numpy as np
from .noise import Driver
from .solver import StraightSolver


class DirectSolver:
    def __init__(self, r, A, lam, x0, H, T, J, p=2, theta=0):
        self.r, self.A = np.asarray(r, float), np.asarray(A, float)
        self.lam, self.x0 = np.asarray(lam, float), np.asarray(x0, float)
        self.d, self.J, self.p, self.T, self.th = len(self.r), J, p, float(T), float(theta)
        self.drv = Driver(H, T, J)

    def rhs(self, l, c, o):
        X0, X1, X2 = c
        r, A, lam, th = self.r, self.A, self.lam, self.th
        o[0][:] = r * X0 + th * lam * (X1 @ l)
        o[1][:] = r[:, None] * X1 + np.multiply.outer(lam * X0, l)
        if self.p == 2:
            o[1][:] += 2 * th * lam[:, None] * (X2 @ l)
            q = np.einsum('i,ij,k->ijk', lam, X1, l)
            o[2][:] = r[:, None, None] * X2 + 0.5 * (q + q.transpose(0, 2, 1))
        L0, L1, L2 = A @ X0, A @ X1, np.tensordot(A, X2, 1)
        for i in range(self.d):
            o[0][i] += X0[i] * L0[i] + X1[i] @ L1[i]
            o[1][i] += X0[i] * L1[i] + L0[i] * X1[i]
            if self.p == 2:
                o[0][i] += 2 * np.sum(X2[i] * L2[i])
                o[1][i] += 2 * (X2[i] @ L1[i] + L2[i] @ X1[i])
                q = np.multiply.outer(X1[i], L1[i]) + 4 * X2[i] @ L2[i]
                o[2][i] += X0[i] * L2[i] + L0[i] * X2[i] + 0.5 * (q + q.T)

    def solve(self, times, ns=8, grade=3.0):
        t, w = StraightSolver.grid(np.r_[0.0, np.asarray(times, float)], ns, grade, self.T)
        bd = self.drv.tables(t)['bd']
        J, d = self.J, self.d
        c = [self.x0.copy(), np.zeros((d, J)), np.zeros((d, J, J) if self.p == 2 else (d, 0, 0))]
        k = [[np.zeros_like(q) for q in c] for _ in range(4)]
        h = 1.0 / ns

        def R(i, y, o):
            if w[i] > 0:
                self.rhs(bd[i], y, o)
                for q in o:
                    q *= w[i]
            else:
                for q in o:
                    q[:] = 0.0
        ad = lambda y, a, z: [u + a * v for u, v in zip(y, z)]
        p, self.Y = 0, []
        for _ in times:
            for _ in range(ns):
                R(p, c, k[0])
                R(p + 1, ad(c, h / 2, k[0]), k[1])
                R(p + 1, ad(c, h / 2, k[1]), k[2])
                R(p + 2, ad(c, h, k[2]), k[3])
                c = [u + (h / 6) * (a + 2 * (b + e) + f) for u, a, b, e, f in zip(c, *k)]
                p += 2
            self.Y.append([q.copy() for q in c])
            p += 1
        return self

    def moments(self):
        m = np.array([y[0] for y in self.Y])
        C = np.array([y[1] @ y[1].T + 2 * np.einsum('iab,jab->ij', y[2], y[2]) for y in self.Y])
        return m, C
