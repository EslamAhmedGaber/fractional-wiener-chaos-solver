"""Error of the sampled methods over independent randomisations (no timing): which setting meets the 1% criterion in the median run."""
from common import *
name, H, method = sys.argv[1], float(sys.argv[2]), sys.argv[3]
M, lam = MODELS[name], .05
R = load(f'ref_{name}_H{H}_th0'); m0, C0, s0 = (np.array(R[k]) for k in ('mean', 'cov', 'cov_se'))
rows = []
if method == 'rqmc':
    jobs = [(dict(n=n, N=8 * 2 ** m), lambda a, n=n, m=m: run_rqmc(M, lam, H, n, m, range(1000 + 8 * a, 1008 + 8 * a)), 9)
            for n, m in ((64, 9), (64, 10), (64, 11), (64, 12), (96, 11), (96, 12), (128, 12), (128, 13))]
else:
    sch = 'exact' if name == 'logistic' else 'rk4'
    jobs = [(dict(n=128, N=2 ** e), lambda a, e=e: run_els(M, lam, H, 128, 2 ** e, sch, 500 + a), 5) for e in (16, 17, 18)]
for setting, fn, reps in jobs:
    z = [criterion(r[0], r[1], r[3], m0, C0, s0) for r in map(fn, range(reps))]
    c = [b for _, b in z]
    rows.append(dict(setting=setting, crit=c, median=float(np.median(c)), mean_err=float(np.median([a for a, _ in z]))))
    print(name, H, method, setting, 'median %.3f  range %.3f-%.3f' % (np.median(c), min(c), max(c)), flush=True)
save(f'random_{name}_H{H}_{method}', dict(model=name, H=H, method=method, rows=rows))
