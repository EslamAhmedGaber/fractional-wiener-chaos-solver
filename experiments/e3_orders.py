"""Moment errors against the number of modes (degree one, each solver against its own limit), largest over eight times."""
from common import *
H = float(sys.argv[1])
M, lam, to = LOG, .05, out_times(LOG)
var = lambda s: s.moments()[1][:, 0, 0]
Js, out = (5, 9, 17, 33, 65), {}
def go(mk, ref):
    r = var(mk(ref))
    return [100 * np.abs(var(mk(J)) / r - 1).max() for J in Js]
out['straight'] = go(lambda J: straight(M, lam, H, (J, 0, 0)).solve(to, 60), 257)
# the direct error decays slowly: extrapolate its limit from J = 257, 513 with the proved order 2H
mk = lambda J: direct(M, lam, H, J, 1).solve(to, 60 if J < 200 else 110)
a, b = var(mk(257)), var(mk(513))
r = b + (b - a) / (2 ** (2 * H) - 1)
out['direct'] = [100 * np.abs(var(mk(J)) / r - 1).max() for J in Js]
rate = lambda e: float(np.polyfit(np.log(Js[1:]), np.log(e[1:]), 1)[0] * -1)
save(f'orders_H{H}', dict(H=H, J=Js, **out, rate_straight=rate(out['straight']), rate_direct=rate(out['direct'])))
print(H, 'direct', np.round(out['direct'], 4), 'rate %.2f' % rate(out['direct']), 'straight', np.round(out['straight'], 5), 'rate %.2f' % rate(out['straight']), flush=True)
