"""LaTeX bodies of all tables of the paper and the supplement, from the stored results.  usage: python make_tables.py <folder>"""
import math, os, sys
from paperdata import *
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
T0 = {}
def put(name, s):
    with open(os.path.join(OUT, name + '.tex'), 'w', newline='\n') as f:
        f.write(s)
f3 = lambda x: f'{x:.0f}' if x >= 99.5 else f'{x:.1f}' if x >= 9.95 else f'{x:.2f}'
f4 = lambda x: f'{x:.0f}' if x >= 99.5 else f'{x:.1f}' if x >= 9.95 else f'{x:.2f}' if x >= .995 else f'{x:.3f}'
sci = lambda x: '0' if x == 0 else f'{x:.4f}' if x >= 1e-3 else f'{x:.1e}'.replace('e-0', r'\cdot10^{-').join(['$', '}$'])
H5 = ' & '.join(f'{H:g}' for H in HS)
CAL = ('WIS', 'pathwise'); NAME = dict(logistic='Logistic', competition='Competition')
A = {(r['model'], r['H'], r['theta']): r for r in accuracy()}

# main table 1
L = [r'\begin{tabular}{@{}lll*{5}{r}@{}}', r'\toprule', r'& & & \multicolumn{5}{c}{Hurst index $H$}\\', r'\cmidrule(l){4-8}', f'Model & Calculus & Method & {H5}\\\\', r'\midrule']
for m in MODELS:
    for t in (0, 1):
        for q, (lab, k) in enumerate(((r'\CC{}, degree 2', 'p2'), (r'\CC{}, degree 3', 'p3'), ('standard, 65 modes', 'direct_65'))):
            c = [f3(A[m, H, t][k][1]) for H in HS]
            c = [rf'\textbf{{{v}}}' if A[m, H, t][k][1] == min(A[m, H, t][z][1] for z in ('p2', 'p3', 'direct_65')) else v for v, H in zip(c, HS)]
            L.append(f"{NAME[m] if t == 0 and q == 0 else ''} & {CAL[t] if q == 0 else ''} & {lab} & " + ' & '.join(c) + r'\\')
        if not (m == 'competition' and t == 1):
            L.append(r'\addlinespace')
L += [r'\bottomrule', r'\end{tabular}']
put('accuracy', '\n'.join(L))

# main table 2
def cell(m, H, me):
    if me == 'default':
        return f4(default_row(m, H)['seconds'])
    r = fastest(m, H, me)
    if r:
        return f4(r['seconds'])
    b = best_error(m, H, me)
    return '--' if b is None else f"({f3(b['crit'])})" if b['crit'] < 9.95 else f"({b['crit']:.0f})"
L = [r'\begin{tabular}{@{}l*{5}{r}@{\hspace{14pt}}*{5}{r}@{}}', r'\toprule', r'& \multicolumn{5}{c}{Logistic, $H=$} & \multicolumn{5}{c}{Competition, $H=$}\\',
     r'\cmidrule(r{12pt}){2-6}\cmidrule{7-11}', f'Method & {H5} & {H5}\\\\', r'\midrule']
for lab, me in ((r'\CC{}, fixed setting', 'default'), ('improved path sampler', 'rqmc'), (r'path method of \cite{ELS26}', 'wis'), (r'GfBm-EM \cite{ELS26}', 'gfbm'),
                ('standard expansion', 'direct'), (r'first-order \cite{NBE23}', 'fwhe')):
    c = [cell(m, H, me) for m in MODELS for H in HS]
    sec = lambda m, H, q: default_row(m, H)['seconds'] if q == 'default' else (fastest(m, H, q) or dict(seconds=9e9))['seconds']
    best = [sec(m, H, me) < 9e9 and sec(m, H, me) == min(sec(m, H, q) for q in ('default', 'rqmc', 'wis', 'gfbm', 'direct', 'fwhe')) for m in MODELS for H in HS]
    L.append(lab + ' & ' + ' & '.join(rf'\textbf{{{v}}}' if b else v for v, b in zip(c, best)) + r'\\')
L.append(r'\midrule')
g = [min(r['seconds'] for r in (fastest(m, H, 'rqmc'), fastest(m, H, 'wis')) if r) / default_row(m, H)['seconds'] for m in MODELS for H in HS]
L.append(r'gain over the best path method & ' + ' & '.join(f'{math.floor(10 * x) / 10:.1f}' for x in g) + r'\\')
L += [r'\bottomrule', r'\end{tabular}']
put('cost', '\n'.join(L))

# supplement: complete accuracy
KEYS = (('p1', '(33,0,0)'), ('p2_9', '(9,9,0)'), ('p2_17', '(17,17,0)'), ('p2', '(33,17,0)'), ('p3', '(33,17,9)'), ('direct_17', 'std 17'), ('direct_65', 'std 65'))
for part, u in (('mean', 0), ('cov', 1)):
    L = [r'\begin{tabular}{@{}llr*{7}{r}@{}}', r'\toprule', r'Model & Calculus & $H$ & ' + ' & '.join(b if 'std' in b else f'${b}$' for _, b in KEYS) + r'\\', r'\midrule']
    for m in MODELS:
        for t in (0, 1):
            for i, H in enumerate(HS):
                L.append(f"{NAME[m] if t == 0 and i == 0 else ''} & {CAL[t] if i == 0 else ''} & {H:g} & " + ' & '.join((f3 if u else sci)(A[m, H, t][k][u]) for k, _ in KEYS) + r'\\')
            if not (m == 'competition' and t): L.append(r'\addlinespace')
    put('s_accuracy_' + part, '\n'.join(L + [r'\bottomrule', r'\end{tabular}']))

# supplement: references
L = [r'\begin{tabular}{@{}llr*{6}{r}@{}}', r'\toprule', r'Model & Calculus & $H$ & mean s.e. & cov.\ s.e. & $n/2$ & $n/4$ & terminal mean & terminal s.d.\\', r'\midrule']
for m in MODELS:
    for t in (0, 1):
        for i, H in enumerate(HS):
            r = load(f'ref_{m}_H{H}_th{t}')
            L.append(f"{NAME[m] if t == 0 and i == 0 else ''} & {CAL[t] if i == 0 else ''} & {H:g} & {sci(r['mean_se_pct'])} & {r['cov_se_pct']:.3f} & {r['grid_change'][1]:.3f} & {r['grid_change'][0]:.3f} & "
                     + ', '.join(f'{v:.4f}' for v in r['mean'][-1]) + ' & ' + ', '.join(f"{r['cov'][-1][k][k] ** .5:.4f}" for k in range(len(r['mean'][-1]))) + r'\\')
        if not (m == 'competition' and t): L.append(r'\addlinespace')
put('s_references', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']))

# supplement: all timed settings
LAB = dict(straight=r'\CC{}', rqmc='improved sampler', wis='published method', gfbm='GfBm-EM', direct='standard', fwhe='first-order')
def setting(r):
    s = r['setting']
    if r['method'] == 'straight': return rf"$({s['J'][0]},{s['J'][1]},{s['J'][2]})$, {s['ns']} steps"
    if r['method'] == 'direct': return rf"${s['J']}$ modes, {s['ns']} steps"
    if r['method'] == 'fwhe': return rf"$\Delta t={s['dt']:g}$"
    return rf"$n={s['n']}$, $2^{{{s['N'].bit_length() - 1}}}$ paths"
for m in MODELS:
    D = {}
    for H in HS:
        for r in cost_rows(m, H):
            D.setdefault((r['method'], setting(r)), {})[H] = r
    L = [r'\begin{tabular}{@{}ll*{5}{r@{\ }r}@{}}', r'\toprule', r'Method & Setting & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{$H={H:g}$}}' for H in HS) + r'\\', r'\midrule']
    last = None
    for me in ('straight', 'rqmc', 'wis', 'gfbm', 'direct', 'fwhe'):
        for (a, s), v in D.items():
            if a != me: continue
            if last not in (None, me): L.append(r'\addlinespace')
            L.append(f"{LAB[me] if last != me else ''} & {s} & " + ' & '.join(f"{f3(v[H]['crit'])} & ({f4(v[H]['seconds'])})" if H in v else r'-- & ' for H in HS) + r'\\')
            last = me
    put(f's_cost_{m}', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']))

# supplement: spread of the criterion over randomisations
for m in MODELS:
    L = [r'\begin{tabular}{@{}ll*{5}{c}@{}}', r'\toprule', r'Method & Setting & ' + ' & '.join(f'$H={H:g}$' for H in HS) + r'\\', r'\midrule']
    for me in ('rqmc', 'wis'):
        R5 = {H: load(f'random_{m}_H{H}_{me}')['rows'] for H in HS}
        for i, r in enumerate(R5[.1]):
            r = dict(r, method=me)
            L.append(f"{LAB[me] if i == 0 else ''} & {setting(r)} & " + ' & '.join(f"{f3(R5[H][i]['median'])} [{f3(min(R5[H][i]['crit']))}, {f3(max(R5[H][i]['crit']))}]" for H in HS) + r'\\')
        if me == 'rqmc': L.append(r'\addlinespace')
    put(f's_random_{m}', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']))

# supplement: predator-prey model against intensity
P = {g: load(f'predator_g{g}') for g in (0.025, 0.05, 0.1)}; Q = {g: load(f'strong_noise_g{g}') for g in (0.15, 0.2)}
K = {g: load(f'correction_g{g}') for g in P}
L = [r'\begin{tabular}{@{}r*{7}{r}@{}}', r'\toprule', r'& \multicolumn{2}{c}{degree 1} & \multicolumn{2}{c}{degree 2} & reference & \multicolumn{2}{c}{control variate}\\',
     r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){7-8}', r'$g$ & mean & cov. & mean & cov. & cov.\ s.e. & variance factor & cov.\ error\\', r'\midrule']
for g in (.025, .05, .1, .15, .2):
    if g in P:
        a, b, se, v, e = P[g]['p1'], P[g]['p2'], P[g]['se_cov'], K[g]['variance_factor'], f3(K[g]['corrected_cov'])
    else:
        a, b = ([Q[g][k]['mean'], Q[g][k]['cov']] for k in ('(17, 0, 0)/8', '(17, 17, 0)/8')); se, v, e = Q[g]['se_cov'], Q[g]['variance_factor_p2'], '--'
    L.append(f'{g:g} & ' + ' & '.join(f4(x) if x < .995 else f3(x) for x in (*a, *b, se)) + f' & {f3(v)} & {e}' + r'\\')
put('s_predator', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']))

# supplement: orders
L = [r'\begin{tabular}{@{}rl*{5}{r}rr@{}}', r'\toprule', r'$H$ & Method & ' + ' & '.join(f'$J={j}$' for j in load('orders_H0.1')['J']) + r' & order & $2H$\\', r'\midrule']
for H in HS:
    d = load(f'orders_H{H}')
    for lab, k in ((r'\CC{}', 'straight'), ('standard', 'direct')):
        L.append(f"{f'{H:g}' if k == 'straight' else ''} & {lab} & " + ' & '.join(f4(x) if x >= 1e-3 else sci(x) for x in d[k]) + f" & {d['rate_' + k]:.2f} & {f'{2 * H:g}' if k == 'direct' else ''}" + r'\\')
put('s_orders', '\n'.join(L + [r'\bottomrule', r'\end{tabular}']))
print('tables written')
