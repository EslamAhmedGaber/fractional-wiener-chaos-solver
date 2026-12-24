"""Predator-prey model: cost of the solver, and the sampled correction against plain RQMC on the same paths."""
from common import *
from e5_saturating import predator, P
g = float(sys.argv[1])
to = P['T'] * np.arange(1, 9) / 8
R = load(f'predator_g{g}')
m0, C0 = np.array(R['mean']), np.array(R['cov'])
sc = np.sqrt(np.einsum('qii->qi', C0)); nr = lambda D: 100 * (np.abs(D) / (sc[:, :, None] * sc[:, None])).max()
s, t_sol, _ = median_time(lambda: predator(g, (17, 17, 0)).solve(to, 8), 5)
_, t_mom, _ = median_time(s.moments, 5)
m, n, seeds = 10, 128, range(50, 58)
(L, res), t_cor, _ = median_time(lambda: reference(s, m, seeds, n), 3)
def plain():
    ps = PathSampler(P['H'], P['T'], n)
    idx = np.rint(to / P['T'] * n).astype(int)
    M, C = np.empty((len(seeds), 8, 2)), np.empty((len(seeds), 8, 2, 2))
    for a, sd in enumerate(seeds):
        _, B = ps(m, sd)
        S = integrate(s.f, s.g, s.s0, P['H'], P['T'], B, idx)
        for q, i in enumerate(idx):
            M[a, q], C[a, q] = exp_stats(S[i])
    k = math.sqrt(len(seeds) - 1)
    return M.mean(0), C.mean(0), M.std(0) / k, C.std(0) / k
Pl, t_pl, _ = median_time(plain, 3)
a, b = errors(*s.moments(), m0, C0)
row = dict(g=g, solver_sec=t_sol + t_mom, solver_mean=a, solver_cov=b, N=8 * 2 ** m, n=n, corrected_sec=t_cor, corrected_cov=nr(L[0][1] - C0), corrected_se=nr(L[0][3]),
           plain_sec=t_pl, plain_cov=nr(Pl[1] - C0), plain_se=nr(Pl[3]), modes=17, exponentials=2 * 25)
row['variance_factor'] = (row['plain_se'] / row['corrected_se']) ** 2
save(f'correction_g{g}', row)
print(row, flush=True)
