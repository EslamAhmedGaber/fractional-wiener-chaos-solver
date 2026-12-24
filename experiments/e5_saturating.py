"""Predator-prey model with Holling type II response and two independent drivers of different Hurst index (Young calculus)."""
from common import *
P = dict(K=10., a=.1, c=.2, e=.1, m=.2, x0=(3., 3.), T=10., H=(.3, .8))
def predator(g, J, H=P['H'], h=.2, eps=1e-6):
    K, a, c, e, m = (P[k] for k in ('K', 'a', 'c', 'e', 'm'))
    la = math.log(a)
    def ex(S):
        X = np.exp(S)
        q = 1 / (1 + a * X[..., 0])
        return np.stack([1 - X[..., 0] / K - c * X[..., 1] * q, -m + e * X[..., 0] * q], -1)
    fam = [saturating([0, 1], (la, [1, 0]), [-c, 0], h, eps), saturating([0, 0], (la, [1, 0]), [0, -e / a], h, eps)]
    return StraightSolver(ExpDrift([1., -m + e / a], [[-1 / K], [0.]], [[1., 0.]], exact=ex, families=fam), np.diag([g, g]), np.log(P['x0']), H, P['T'], J, theta=1)
if __name__ == '__main__':
    g = float(sys.argv[1])
    to = P['T'] * np.arange(1, 9) / 8
    s = predator(g, (17, 17, 0)).solve(to, 8)
    L, _ = reference(s, 12, range(8), 512, strides=(1, 2))
    (m0, C0, sm, sC), (m1, C1, _, _) = L
    sc = np.sqrt(np.einsum('qii->qi', C0)); nr = lambda D: 100 * (np.abs(D) / (sc[:, :, None] * sc[:, None])).max()
    row = dict(g=g, mean=m0, cov=C0, se_cov=nr(sC), se_mean=100 * (sm / m0).max(), grid=nr(C1 - C0), terms=[len(f[2]) for f in s.f.families])
    for tag, J in (('p1', (17, 0, 0)), ('p2_9', (9, 9, 0)), ('p2', (17, 17, 0)), ('p2_33', (33, 17, 0))):
        row[tag] = errors(*predator(g, J).solve(to, 8).moments(), m0, C0)
    save(f'predator_g{g}', row)
    print(g, {k: np.round(v, 4) for k, v in row.items() if k not in ('mean', 'cov')}, 'corr T %.3f' % (C0[-1][0, 1] / sc[-1].prod()), 'cv', (sc[-1] / m0[-1]).round(3), flush=True)
