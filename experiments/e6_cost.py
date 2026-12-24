"""Work-precision benchmark: single thread, interleaved rounds, medians for every method.  Every timer covers model construction,
noise construction or path generation, integration and the readout of means and covariances at eight times."""
from common import *
name, H = sys.argv[1], float(sys.argv[2])
only = sys.argv[4].split('+') if len(sys.argv) > 4 else None        # rerun selected methods and merge them into the stored file
M, lam = MODELS[name], .05
to = out_times(M)
R = load(f'ref_{name}_H{H}_th0')
m0, C0, s0 = (np.array(R[k]) for k in ('mean', 'cov', 'cov_se'))
z = np.zeros_like(C0)
jobs = []
def add(method, setting, fn, rounds):
    jobs.append(dict(method=method, setting=setting, fn=fn, rounds=rounds, t=[]))
for J, ns in (((9, 9, 0), 4), ((17, 17, 0), 4), ((17, 17, 0), 6), ((33, 17, 0), 6), ((33, 17, 9), 8)):
    add('straight', dict(J=J, ns=ns), lambda J=J, ns=ns: straight(M, lam, H, J).solve(to, ns).moments(), 9)
for J, ns in ((17, 6), (33, 8), (65, 12), (129, 32)):
    add('direct', dict(J=J, ns=ns, p=2), lambda J=J, ns=ns: direct(M, lam, H, J, 2).solve(to, ns).moments(), 9 if J < 129 else 5)
for n, m in ((64, 9), (64, 10), (64, 11), (64, 12), (96, 11), (96, 12), (128, 12), (128, 13)):
    add('rqmc', dict(n=n, N=8 * 2 ** m), lambda n=n, m=m: run_rqmc(M, lam, H, n, m, range(100, 108)), 5 if m < 12 else 3)
sch = 'exact' if name == 'logistic' else 'rk4'
for n, e in ((128, 16), (128, 17), (128, 18)):
    add('wis', dict(n=n, N=2 ** e), lambda n=n, e=e: run_els(M, lam, H, n, 2 ** e, sch, 7), 5 if name == 'logistic' and e < 18 else 3)
for n, e in ((256, 14), (512, 14)):
    add('gfbm', dict(n=n, N=2 ** e), lambda n=n, e=e: run_els(M, lam, H, n, 2 ** e, 'em', 9), 3)
if name == 'logistic' and H > .5:
    for dt in (.05, .0125, .003125):
        add('fwhe', dict(dt=dt), lambda dt=dt: run_fwhe(lam, H, dt), 9)
if only:
    jobs = [j for j in jobs if j['method'] in only]
if len(sys.argv) > 3 and sys.argv[3] == 'quick':                       # quick check of the script itself
    for j in jobs: j['rounds'] = 1
for r in range(max(j['rounds'] for j in jobs)):
    for j in jobs:
        if r < j['rounds']:
            t0 = time.perf_counter(); j['r'] = j['fn'](); j['t'].append(time.perf_counter() - t0)
rows = []
for j in jobs:
    r = j['r']
    a, b = errors(r[0], r[1], m0, C0)
    c = criterion(r[0], r[1], r[3] if len(r) > 2 else z, m0, C0, s0)[1]
    rows.append(dict(method=j['method'], setting=j['setting'], mean=a, cov=b, crit=c, seconds=float(np.median(j['t'])), all=j['t']))
    print(name, H, j['method'], j['setting'], 'mean %.4f cov %.3f crit %.3f  %.4f s (%.4f-%.4f)' % (a, b, c, np.median(j['t']), min(j['t']), max(j['t'])), flush=True)
if only:
    old = load(f'cost_{name}_H{H}')['rows']
    rows = [r for r in old if r['method'] not in only] + rows
if len(sys.argv) <= 3 or only:
    save(f'cost_{name}_H{H}', dict(model=name, H=H, rows=rows))
