"""Benchmark models in straightened coordinates."""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import math
import numpy as np
from coschaos import ExpDrift, StraightSolver
from coschaos.special import saturating
def logistic(lam, H, J, th=0, T=20., **k):
    return StraightSolver(ExpDrift([.5], [[-.01]], [[1.]]), [lam], [math.log(.5)], H, T, J, th, **k)
def competition(lam, H, J, th=0, T=16., **k):
    return StraightSolver(ExpDrift([.6, .4], [[-.014, -.008], [-.004, -.009]], np.eye(2)), np.broadcast_to(lam, 2), [math.log(4)] * 2, H, T, J, th, **k)
