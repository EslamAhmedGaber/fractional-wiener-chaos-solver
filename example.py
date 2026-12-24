"""Stochastic logistic growth with rough noise (H = 0.1), Wick-Ito-Skorohod calculus: one deterministic solve."""
from math import log
import numpy as np
from coschaos import ExpDrift, StraightSolver

T = 20.0
times = T * np.arange(1, 9) / 8
drift = ExpDrift([0.5], [[-0.01]], [[1.0]])
mean, cov = StraightSolver(drift, [0.05], [log(0.5)], 0.1, T, (33, 17, 0), theta=0).solve(times, 6).moments()
for t, m, c in zip(times, mean[:, 0], cov[:, 0, 0]):
    print(f't = {t:5.2f}   mean = {m:8.4f}   standard deviation = {c ** 0.5:7.4f}')
