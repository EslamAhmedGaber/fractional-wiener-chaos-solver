"""Every number quoted in the paper, computed from the stored results, with the claims of the text as assertions.
Writes ../results/numbers.json.  Rounding is outward for bounds (up for errors, down for gains)."""
import math, json, os
from paperdata import *

N = {}
up = lambda x, d: f'{math.ceil(x * 10 ** d - 1e-9) / 10 ** d:.{d}f}'
dn = lambda x, d: f'{math.floor(x * 10 ** d + 1e-9) / 10 ** d:.{d}f}'
rd = lambda x, d: f'{x:.{d}f}'
sig = lambda x: rd(x, 0) if x >= 9.95 else rd(x, 1)

# ---------------------------------------------------------------- accuracy
A = accuracy()
assert len(A) == 20
cov = lambda r, k: r[k][1]
N['AccMaxUp'] = N['AccMax'] = up(max(cov(r, 'p2') for r in A), 2)
N['MeanMaxUp'] = up(max(r['p2'][0] for r in A), 3)
smooth = [r for r in A if r['H'] >= .55]
N['AccSmoothTwo'], N['AccSmoothThree'] = up(max(cov(r, 'p2') for r in smooth), 2), up(max(cov(r, 'p3') for r in smooth), 2)
assert max(cov(r, 'p3') for r in smooth) < .5 * max(cov(r, 'p2') for r in smooth)
N['AccOne'] = rd(max(cov(r, 'p1') for r in A), 1)
rough = [r for r in A if r['H'] == .1]
assert min(cov(r, 'direct_65') for r in rough) > 50 and all(cov(r, 'direct_65') < 1 for r in A if r['H'] == .95)
assert all(abs(cov(r, 'p3') - cov(r, 'p2')) < .05 for r in rough)
lg = next(r for r in A if r['model'] == 'logistic' and r['H'] == .1 and r['theta'] == 0)
N['DirRough'], N['AccRough'] = rd(cov(lg, 'direct_65'), 0), rd(cov(lg, 'p2'), 2)
R = load('cost_logistic_H0.1')['rows']
N['DirRoughThirty'] = rd(next(r['cov'] for r in R if r['method'] == 'direct' and r['setting']['J'] == 33), 0)
assert abs(next(r['cov'] for r in R if r['method'] == 'straight' and r['setting'] == DEFAULT) - cov(lg, 'p2')) < 1e-3

# ---------------------------------------------------------------- orders
o = {H: load(f'orders_H{H}') for H in HS}
N['OrdDirFive'], N['OrdDirSixtyFive'], N['OrdStrSixtyFive'] = rd(o[.1]['direct'][0], 0), rd(o[.1]['direct'][-1], 0), rd(o[.1]['straight'][-1], 2)
N['RateDirRough'], N['RateStrRough'] = rd(o[.1]['rate_direct'], 2), rd(o[.1]['rate_straight'], 1)
N['RateDirMid'], N['RateStrMid'] = rd(o[.55]['rate_direct'], 1), rd(o[.55]['rate_straight'], 1)
assert all(abs(o[H]['rate_direct'] - 2 * H) < .1 for H in HS) and all(o[H]['rate_straight'] > 2.1 for H in HS)
S = {H: load(f'strong_H{H}') for H in (0.1, 0.3, 0.55, 0.8)}
w = [min(q['rate_first'], q['rate_second']) for q in S.values()]
assert all(a > q['theory'] - .005 for a, q in zip(w, S.values()))
N["StrongList"] = f"{w[0]:.2f}, {w[1]:.2f}, {w[2]:.2f} and {w[3]:.2f}"
assert abs(S[.1]['rate_first'] - 1.1) < .06 and abs(S[.3]['rate_first'] - 1.3) < .06

# ---------------------------------------------------------------- cost
sec, own, pub, miss = [], [], [], 0
for m in MODELS:
    for H in HS:
        d = default_row(m, H); assert d['crit'] < 1 and d['mean'] < 1
        q, p = fastest(m, H, 'rqmc'), fastest(m, H, 'wis')
        assert q is not None and fastest(m, H, 'gfbm') is None
        sec.append(d['seconds']); own.append(q['seconds'] / d['seconds'])
        miss += p is None
        pub.append((p or max((r for r in cost_rows(m, H) if r['method'] == 'wis'), key=lambda r: r['seconds']))['seconds'] / d['seconds'])
N['SecMin'], N['SecMax'] = dn(min(sec), 2), up(max(sec), 2)
N['OwnMin'], N['OwnMax'] = dn(min(own), 1), dn(max(own), 0)
N['PubMin'] = dn(min(pub), 0)
N['PubMissWord'] = ['none', 'one', 'two', 'three', 'four', 'five', 'six'][miss]
f = fastest('logistic', .55, 'fwhe'); f = f or best_error('logistic', .55, 'fwhe')
N['FwheErrMid'], N['FwheSec'] = rd(best_error('logistic', .55, 'fwhe')['crit'], 1), rd(best_error('logistic', .55, 'fwhe')['seconds'], 2)
N['FwheMeets'] = str(fastest('logistic', .55, 'fwhe') is not None)
N['FwheFloorMid'], N['FwheFloorHigh'] = rd(best_error('logistic', .75, 'fwhe')['crit'], 1), rd(best_error('logistic', .95, 'fwhe')['crit'], 0)
for m, t in (('logistic', 'Log'), ('competition', 'Comp')):        # H = .95: standard expansion < default setting, J = (9, 9, 0) < standard expansion
    a = next(r for r in cost_rows(m, .95) if r['method'] == 'straight' and r['setting']['J'] == [9, 9, 0])
    b, c = fastest(m, .95, 'direct'), default_row(m, .95)
    assert a['crit'] < 1 and a['seconds'] < b['seconds'] < c['seconds']
    N['Small' + t], N['DirHigh' + t], N['DefHigh' + t] = (rd(r['seconds'], 3) for r in (a, b, c))
assert all((fastest(m, H, 'direct') or dict(seconds=9e9))['seconds'] > default_row(m, H)['seconds'] for m in MODELS for H in HS if H < .95)
U = [load(f'euler_{m}_H{H}') for m in MODELS for H in HS]
N['EulerFloor'] = dn(min(r['cov'] for r in U), 1); assert min(r['cov'] for r in U) > 1
N['DirRoughFloor'] = dn(min(best_error(m, H, 'direct')['crit'] for m in MODELS for H in (.1, .25)), 0)

# ---------------------------------------------------------------- event, control variate
E = load('event')
for H, t in (('0.95', ''), ('0.75', 'Mid'), ('0.55', 'Low')):
    d = 1 if H != '0.55' else 2
    N['EvTwo' + t], N['EvThree' + t], N['EvRef' + t] = (rd(100 * E[H][k], d) for k in ('p2', 'p3', 'ref'))
    assert abs(E[H]['p3'] - E[H]['ref']) < 3 * math.hypot(E[H]['ref_se'], math.sqrt(E[H]['ref'] / 2 ** 20))
N['EvRefSE'] = up(100 * E['0.95']['ref_se'], 2); N['EvSec'] = rd(max(E[H]['p2_sec'] for H in E), 1)
assert E['0.95']['ref'] / E['0.55']['ref'] > 100
C = [r['second'] for r in load('control')]
N['CVmin'], N['CVmax'] = dn(min(C), 0), dn(max(C), 0)

# ---------------------------------------------------------------- predator-prey
P = {g: load(f'predator_g{g}') for g in (0.025, 0.05, 0.1)}; Q = {g: load(f'strong_noise_g{g}') for g in (0.1, 0.15, 0.2)}
K = {g: load(f'correction_g{g}') for g in (0.025, 0.05, 0.1)}
for t, g in (('A', .025), ('B', .05), ('C', .1)):
    e = P[g]['p2'][1]; N['Pred' + t] = rd(e, 2) if e < 1 else rd(e, 1)
    N['PredOne' + t] = rd(P[g]['p1'][1], 1 if P[g]['p1'][1] < 10 else 0)
    N['PredVar' + t] = sig(K[g]['variance_factor'])
two = lambda g, k='(17, 17, 0)/8': Q[g][k]['cov']
assert abs(two(.1) - P[.1]['p2'][1]) < .15
N['PredD'], N['PredE'] = rd(two(.15), 0), rd(two(.2), 0)
dis = max(abs(two(g, k) - two(g)) for g in Q for k in ('(17, 17, 0)/16', '(33, 17, 0)/8'))
N['PredDisc'] = up(dis, 1)
N['PredVarD'] = rd(Q[.15]['variance_factor_p2'], 1); assert Q[.15]['variance_factor_p2'] < 1 and all(q['variance_factor_p1'] < 1 for q in Q.values())
assert P[.1]['p1'][1] - P[.1]['p2'][1] > 80
B = load('strong_noise_boundary'); ok = {(v['last_ok'], v['first_stop']) for v in B.values()}; assert len(ok) == 1
N['StopOk'], N['StopFirst'] = (f'{v:.2f}' for v in ok.pop())
N['StopMargin'] = rd(Q[.2]['(17, 17, 0)/8']['margin'], 2)
N['PredScale'] = rd(.2 * 10 ** .8, 2); N['PredSec'] = rd(K[.05]['solver_sec'], 2)
cv = [math.sqrt(P[.05]['cov'][-1][i][i]) / P[.05]['mean'][-1][i] for i in (0, 1)]
N['PredCVprey'], N['PredCVpred'] = (rd(v, 2) for v in cv)
assert P[.05]['terms'] == [25, 25] and K[.05]['corrected_sec'] > 0

# ---------------------------------------------------------------- references
F = [load(f'ref_{m}_H{H}_th{t}') for m in MODELS for H in HS for t in (0, 1)]
N['RefSE'], N['RefGrid'] = up(max(r['cov_se_pct'] for r in F), 2), up(max(r['grid_change'][1] for r in F), 2)
dif, ise = 0, 0
for m in MODELS:
    I = json.load(open(os.path.join(R_DIR, '..', 'data', f'independent_{m}.json')))
    for H in (.55, .75, .95):
        r, q = load(f'ref_{m}_H{H}_th0'), I[str(H)]
        for k in range(8):
            c0, c1 = r['cov'][k], q['cov'][k] if 'cov' in q else [[q['var'][k]]]
            s1 = q['cov_se'][k] if 'cov_se' in q else [[q['var_se'][k]]]
            for i in range(len(c0)):
                for j in range(len(c0)):
                    z = math.sqrt(c0[i][i] * c0[j][j]); dif, ise = max(dif, 100 * abs(c0[i][j] - c1[i][j]) / z), max(ise, 100 * s1[i][j] / z)
N['RefIndep'], N['RefIndepSE'] = up(dif, 2), up(ise, 2)
with open(os.path.join(R_DIR, 'numbers.json'), 'w') as fh:
    json.dump(N, fh, indent=1)
if __name__ == '__main__':
    print(json.dumps(N, indent=0)); print('ratios own', [round(x, 1) for x in own], 'pub', [round(x) for x in pub])
