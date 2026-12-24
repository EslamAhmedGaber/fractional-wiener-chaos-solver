"""Predator-prey model: mean and standard deviation of both species over time from the degree-two solver."""
from common import *
from e5_saturating import predator, P
g = .05
s = predator(g, (17, 17, 0)).solve(P['T'] * np.arange(1, 9) / 8, 8, dense=True)
s.idx, s.Y = [i for i, _ in s.dense], [y for _, y in s.dense]
m, C = s.moments()
save('trajectory', dict(g=g, t=s.t[s.idx], mean=m, sd=np.sqrt(np.maximum(np.einsum('qii->qi', C), 0)), corr=C[:, 0, 1] / np.sqrt(np.maximum(C[:, 0, 0] * C[:, 1, 1], 1e-300))))
print(len(m), m[-1], np.sqrt(np.diag(C[-1])))
