"""GfBm-EM with 512 steps and 2^18 paths: is the 1% criterion missed because of the time step or because of sampling?  (no timing)"""
from common import *
name, H = sys.argv[1], float(sys.argv[2])
M, lam = MODELS[name], .05
R = load(f'ref_{name}_H{H}_th0'); m0, C0, s0 = (np.array(R[k]) for k in ('mean', 'cov', 'cov_se'))
r = run_els(M, lam, H, 512, 2 ** 18, 'em', 900)
a, b = errors(r[0], r[1], m0, C0)
c = criterion(r[0], r[1], r[3], m0, C0, s0)[1]
save(f'euler_{name}_H{H}', dict(model=name, H=H, n=512, N=2 ** 18, mean=a, cov=b, crit=c))
print(name, H, 'mean %.3f cov %.3f crit %.3f' % (a, b, c))
