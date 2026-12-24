"""Variance reduction of the chaos surrogate as a control variate (plain Monte Carlo, one time grid, terminal variance)."""
from common import *
out = []
for name, H in (('logistic', .1), ('logistic', .95), ('competition', .1), ('competition', .95)):
    M = MODELS[name]
    to = out_times(M, 2)
    s = straight(M, .05, H, (33, 17, 0)).solve(to, 24)
    ps = PathSampler([H], M['T'], 256, s.drv)
    f, d = s.f, s.d
    xi, B = ps(14, 5, 'mc')
    S = integrate(f, s.g, s.s0, [H], M['T'], B, [256], True)[256]
    v = M['T'] ** (2 * H)
    w = np.exp(-.05 * B[:, -1, 0] - .5 * .0025 * v)
    e = np.zeros(d); e[-1] = 1
    X = np.exp(S @ e)
    Y = s.exp_on_path(1, xi + .05 * s.b[s.idx[1], 0], B[:, -1] + .05 * v, e)
    mu = (w * X).mean()
    a, b = w * (X - mu) ** 2, w * (Y - mu) ** 2
    out.append(dict(model=name, H=H, mean=float((w * X).var() / (w * (X - Y)).var()), second=float(a.var() / (a - b).var())))
    print(out[-1], flush=True)
save('control', out)
