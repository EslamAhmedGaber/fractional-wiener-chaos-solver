"""Drifts with saturating terms as finite sums of (complex) exponentials."""
import math
import numpy as np


def sigmoid_exponents(h=0.2, eps=1e-7, c=0.5):
    """1/(1+e^u) = Re sum_n a_n e^{-z_n u} (|u| <= about 2 pi/h - 2|log eps|/... ), z_n = 1/2 + i n h.

    Trapezoidal rule for the Mellin-Barnes integral 1/(1+e^u) = e^{-u/2} (1/2) int sech(pi w) e^{-i w u} dw."""
    N = int(math.ceil(math.log(2 / eps) / (math.pi * h)))
    n = np.arange(N + 1)
    a = h / np.cosh(math.pi * n * h)
    a[0] *= 0.5
    return a, c + 1j * n * h


def saturating(alpha, beta, coef, h=0.2, eps=1e-7):
    """Family for coef (d,) * e^{alpha.s} / (1 + e^{b0 + beta.s});  beta = (b0, vector)."""
    b0, bv = beta
    a, z = sigmoid_exponents(h, eps)
    w = -z.imag
    bv = np.asarray(bv, float)
    return (np.asarray(alpha, float) - 0.5 * bv, bv, w, np.multiply.outer(np.asarray(coef, float), a * np.exp(-z * b0)))
