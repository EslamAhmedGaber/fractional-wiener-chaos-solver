"""Surrogate-controlled references: 8 scrambles of 2^12 paths, n = 1024, with paired grids n = 512 and 256
as a check of the time discretisation, for one model, H and calculus."""
from common import *
name, H, th = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
M, lam = MODELS[name], .05
to, d = out_times(M), len(M['r'])
t0 = time.perf_counter()
s = straight(M, lam, H, (33, 17, 5), th).solve(to, 12)
L, res = reference(s, 12, range(8), 1024, strides=(1, 2, 4))
(m, C, sm, sC) = L[0]
sc = np.sqrt(np.einsum('qii->qi', C))
nr = lambda D: 100 * (np.abs(D) / (sc[:, :, None] * sc[:, None])).max()
g1, g2 = nr(L[1][1] - L[0][1]), nr(L[2][1] - L[1][1])
save(f'ref_{name}_H{H}_th{th}', dict(model=name, H=H, theta=th, lam=lam, times=to, mean=m, cov=C, mean_se=sm, cov_se=sC,
     grid_change=[g2, g1],
     cov_se_pct=nr(sC), mean_se_pct=100 * (sm / m).max(), seconds=time.perf_counter() - t0))
print(name, H, th, 'se cov %.4f%%' % nr(sC), 'grid %.4f %.4f' % (g2, g1), '%.0fs' % (time.perf_counter() - t0), flush=True)
