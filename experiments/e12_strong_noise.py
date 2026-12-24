"""Predator-prey model at strong noise: degree two against a plain RQMC reference; where and why the solver stops."""
from common import *
from e5_saturating import predator, P
from coschaos.solver import NotIntegrable
to = P['T'] * np.arange(1, 9) / 8
def margin(s):
    lo = 1.
    for _, y in s.dense:
        C = s.split(y)[2]
        for k in ((1, 0), (0, 1), (2, 0), (0, 2), (1, 1)):
            lo = min(lo, np.linalg.eigvalsh(np.eye(C.shape[1]) - 2 * np.tensordot(k, C, 1))[0])
    return float(lo)
def plain(g, m, seeds, n):
    s = predator(g, (17, 0, 0)); s.prepare(np.array([0., P['T']]))
    ps = PathSampler(P['H'], P['T'], n); idx = np.rint(to / P['T'] * n).astype(int); M, C = [], []
    for sd in seeds:
        _, B = ps(m, sd); S = integrate(s.f, s.g, s.s0, P['H'], P['T'], B, idx)
        q = [exp_stats(S[i]) for i in idx]; M.append([a for a, _ in q]); C.append([b for _, b in q])
    M, C = np.array(M), np.array(C); k = math.sqrt(len(seeds) - 1)
    return M.mean(0), C.mean(0), M.std(0) / k, C.std(0) / k
if sys.argv[1] == 'boundary':          # largest intensity on a 0.01 grid for which the solver completes
    out = {}
    for J in ((9, 9, 0), (17, 17, 0), (33, 17, 0)):
        lim = None
        for q in range(15, 32):
            try:
                predator(q / 100, J).solve(to, 8); lim = q / 100
            except NotIntegrable:
                break
        out[str(J)] = dict(last_ok=lim, first_stop=q / 100); print(J, out[str(J)], flush=True)
    save('strong_noise_boundary', out); sys.exit()
g = float(sys.argv[1])
m0, C0, sm, sC = plain(g, 13, range(200, 216), 256)
sc = np.sqrt(np.einsum('qii->qi', C0)); nr = lambda D: 100 * (np.abs(D) / (sc[:, :, None] * sc[:, None])).max()
row = dict(g=g, N=16 * 2 ** 13, se_mean=100 * (sm / m0).max(), se_cov=nr(sC), cv=(sc[-1] / m0[-1]))
for J, ns in (((17, 0, 0), 8), ((17, 17, 0), 8), ((17, 17, 0), 16), ((33, 17, 0), 8)):
    try:
        s = predator(g, J).solve(to, ns, dense=True)
        a, b = errors(*s.moments(), m0, C0)
        row[f'{J}/{ns}'] = dict(mean=a, cov=b, margin=margin(s) if J[1] else None, maxW=float(np.abs(s.Y[-1]).max()))
    except (NotIntegrable, FloatingPointError, ValueError) as ex:
        row[f'{J}/{ns}'] = dict(stop=str(ex))
# variance of the sampled correction relative to plain sampling, on the same 2^13 paths, for both surrogates
pse = nr(plain(g, 10, range(50, 58), 128)[3])
for tag, J in (('p1', (17, 0, 0)), ('p2', (17, 17, 0))):
    try:
        (L,), _ = reference(predator(g, J).solve(to, 8), 10, range(50, 58), 128)
        row[f'variance_factor_{tag}'] = (pse / nr(L[3])) ** 2
    except NotIntegrable:
        row[f'variance_factor_{tag}'] = None
save(f'strong_noise_g{g}', row); print(g, {k: (v if not isinstance(v, np.ndarray) else v.round(3)) for k, v in row.items()}, flush=True)
