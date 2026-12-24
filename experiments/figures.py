"""Figures of the paper, drawn from the stored results.  usage: python figures.py [2 3 4] <output folder>"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, FixedLocator, FixedFormatter
try:                                        # the authors' layout tool, if it is on PYTHONPATH
    from sps import StudioFigure, idioms, TOKENS
    from sps.style import despine, clean_grid, fs
except ImportError:                         # plain matplotlib with the same data, colours and sizes
    from figstyle import StudioFigure, idioms, TOKENS, despine, clean_grid, fs
from paperdata import *
OUT = sys.argv[-1]
which = sys.argv[1:-1] or ['2', '3', '4']
tk = TOKENS


def ticks(ax, axis, vals, labs=None):
    a = ax.xaxis if axis == 'x' else ax.yaxis
    a.set_major_locator(FixedLocator(vals)); a.set_major_formatter(FixedFormatter(labs or [f'{v:g}' for v in vals]))
    a.set_minor_formatter(NullFormatter())


def fig2():
    s = StudioFigure(preset='elsarticle-3p', height_mm=58)
    G = s.grid(1, 3, width_ratios=[1, 1.05, 1])
    a, b, c = (s.add_ax(G[0, i]) for i in range(3))
    K = load('kernel'); x = np.array(K['s']); g = K['lam']
    full, corr = np.array(K['full']) / g, np.array(K['corr']) / g
    despine(a); clean_grid(a, axis='both')
    v, o = tk.stroke('vermillion'), tk.stroke('blue')
    a.plot(np.r_[x, K['t']], np.r_[full, 0], color=v, lw=tk.line('focus'), ls=(0, (3, 1.6)), zorder=4)
    a.plot([K['t'], 8], [0, 0], color=v, lw=tk.line('focus'), ls=(0, (3, 1.6)), zorder=4)
    a.plot(np.r_[x, 8], np.r_[corr, 0], color=o, lw=tk.line('focus'), zorder=5)
    a.set_xlim(0, 8); a.set_ylim(-.3, 1.15); a.set_xticks([0, 2, 4, 5, 6, 8], ['0', '2', '4', '$t$', '6', '8'])
    a.set_xlabel('Time $s$'); a.set_ylabel(r'Scaled mean derivative')
    a.annotate('state $X_t$', (6.1, .62), color=tk.text_colour('vermillion'), fontsize=fs('label'), ha='center')
    a.annotate('jump', (5.22, .28), color=tk.text_colour('vermillion'), fontsize=fs('label'), ha='left')
    a.annotate('correction $W$', (1.1, .16), color=tk.text_colour('blue'), fontsize=fs('label'), ha='left', weight='bold')
    s.panel_header(a, 'a', 'Derivative with respect to noise')
    D = {H: load(f'orders_H{H}') for H in (0.1, 0.55)}
    ser = [dict(x=D[.1]['J'], y=D[.1]['direct'], label='standard, $H=0.1$', colour='vermillion', marker='s', linestyle='--'),
           dict(x=D[.55]['J'], y=D[.55]['direct'], label='standard, $H=0.55$', colour='orange', marker='^', linestyle='--'),
           dict(x=D[.1]['J'], y=D[.1]['straight'], label='CosChaos, $H=0.1$', colour='blue', marker='o', linestyle='-', linewidth=1.6),
           dict(x=D[.55]['J'], y=D[.55]['straight'], label='CosChaos, $H=0.55$', colour='green', marker='D', linestyle='-', linewidth=1.6)]
    idioms.plot_convergence_loglog(b, ser, labels='none', studio=s, xlabel='Modes $J$', ylabel=r'Covariance error (%)')
    b.set_xlim(4.3, 78); b.set_ylim(5e-3, 200); ticks(b, 'x', D[.1]['J']); ticks(b, 'y', [.01, .1, 1, 10, 100])
    s.panel_header(b, 'b', 'Error of the covariances')
    h = np.linspace(.02, .98, 97)
    despine(c); clean_grid(c, axis='both')
    c.plot(h, h, color=tk.stroke('vermillion'), lw=tk.line('focus'), ls=(0, (3, 1.6)), zorder=4)
    c.plot(h, np.minimum(1 + h, .5 + 2 * h), color=tk.stroke('blue'), lw=tk.line('focus'), zorder=4)
    S = [load(f'strong_H{q}') for q in (0.1, 0.3, 0.55, 0.8)]
    c.plot([q['H'] for q in S], [q['rate_first'] for q in S], ls='none', marker='o', ms=6.8, mfc=tk.colour('paper'), mec=tk.stroke('blue'), mew=1.1, zorder=6)
    c.plot([q['H'] for q in S], [q['rate_second'] for q in S], ls='none', marker='D', ms=4.2, color=tk.stroke('blue'), mec=tk.colour('paper'), mew=.5, zorder=6)
    c.set_xlim(0, 1); c.set_ylim(0, 2.1); c.set_xticks([0, .25, .5, .75, 1], ['0', '0.25', '0.5', '0.75', '1']); c.set_yticks([0, .5, 1, 1.5, 2])
    c.set_xlabel('Hurst index $H$'); c.set_ylabel('Order in $J$')
    c.annotate(r'bound $\varrho(H)$', (.62, 1.36), color=tk.text_colour('blue'), fontsize=fs('label'), weight='bold', ha='left', va='top')
    c.annotate('barrier $H$', (.62, .5), color=tk.text_colour('vermillion'), fontsize=fs('label'), ha='left', va='top')
    s.panel_header(c, 'c', 'Order of the r.m.s. error')
    mk = lambda n, m, ls, lab: (plt.Line2D([], [], color=tk.stroke(n), marker=m, ls=ls, ms=4, lw=1.3, mec=tk.colour('paper'), mew=.4), lab)
    H = [mk('vermillion', 's', '--', 'standard, $H=0.1$'), mk('blue', 'o', '-', 'CosChaos, $H=0.1$'),
         (plt.Line2D([], [], color=tk.stroke('blue'), marker='o', ls='none', ms=5, mfc=tk.colour('paper'), mew=1.1), 'measured, degree 1'),
         mk('orange', '^', '--', 'standard, $H=0.55$'), mk('green', 'D', '-', 'CosChaos, $H=0.55$'),
         (plt.Line2D([], [], color=tk.stroke('blue'), marker='D', ls='none', ms=4.2, mec=tk.colour('paper'), mew=.5), 'measured, degree 2')]
    s.add_key([q[0] for q in H], [q[1] for q in H], where='bottom', ncol=3)
    return s, 'Figure_2'


STY = [('direct', 'standard expansion', 'orange', 's', (0, (3, 1.6))), ('fwhe', 'first-order expansion', 'purple', 'v', (0, (1, 1.2))),
       ('gfbm', 'Euler scheme (GfBm-EM)', 'grey', 'X', (0, (1, 1.2))), ('wis', 'published path method', 'vermillion', '^', (0, (4, 1.2, 1, 1.2))),
       ('rqmc', 'improved path sampler', 'green', 'D', (0, (5, 1.2))), ('straight', 'CosChaos', 'blue', 'o', '-')]


def fig3():
    s = StudioFigure(preset='elsarticle-3p', height_mm=98)
    G = s.grid(2, 3)
    axs = {}
    for i, model in enumerate(MODELS):
        for j, H in enumerate((0.1, 0.55, 0.95)):
            ax = axs[i, j] = s.add_ax(G[i, j]); despine(ax); clean_grid(ax, axis='both')
            ax.set_xscale('log'); ax.set_yscale('log')
            R = cost_rows(model, H)
            for me, _, col, mk, ls in STY:
                q = sorted((r['seconds'], r['crit']) for r in R if r['method'] == me)
                if not q:
                    continue
                own = me == 'straight'
                ax.plot(*zip(*q), color=tk.stroke(col), marker=mk, ls=ls, lw=1.9 if own else 1.05, ms=5 if own else 3.8,
                        mec=tk.colour('paper'), mew=.5, zorder=6 if own else 4)
            ax.axhline(1, color=tk.stroke('neutral'), lw=.8, ls=(0, (2.2, 1.5)), zorder=2, gid='sps:guide')
            ax.set_xlim(2e-3, 40); ax.set_ylim(.03, 200)
            ticks(ax, 'x', [.01, .1, 1, 10]); ticks(ax, 'y', [.1, 1, 10, 100])
            if i == 1: ax.set_xlabel('Time (s)')
            if j == 0: ax.set_ylabel('Covariance error (%)')
            s.panel_header(ax, 'abcdef'[3 * i + j], f'{model.capitalize()}, $H={H:g}$')
    axs[0, 0].annotate('1% target', (2.4e-3, .82), fontsize=fs('label'), color=tk.text_colour('neutral'), va='top')
    H = [plt.Line2D([], [], color=tk.stroke(c), marker=m, ls=l, lw=1.9 if me == 'straight' else 1.05, ms=5 if me == 'straight' else 3.8, mec=tk.colour('paper'), mew=.5)
         for me, _, c, m, l in STY[::-1]]
    s.add_key(H, [q[1] for q in STY[::-1]], where='bottom', ncol=3)
    return s, 'Figure_3'


def fig4():
    s = StudioFigure(preset='elsarticle-3p', height_mm=60)
    G = s.grid(1, 2, width_ratios=[1.25, 1])
    a, b = s.add_ax(G[0, 0]), s.add_ax(G[0, 1])
    T, R = load('trajectory'), load('predator_g0.05')
    t, m, sd = np.array(T['t']), np.array(T['mean']), np.array(T['sd'])
    m0, C0 = np.array(R['mean']), np.array(R['cov']); to = 10 * np.arange(1, 9) / 8
    despine(a); clean_grid(a, axis='both')
    for k, col, ls, lab in ((0, 'blue', '-', 'prey'), (1, 'vermillion', (0, (4, 1.4)), 'predator')):
        a.fill_between(t, m[:, k] - sd[:, k], m[:, k] + sd[:, k], color=tk.tint(col, 20), lw=0, zorder=2, gid='sps:area')
        a.plot(t, m[:, k], color=tk.stroke(col), ls=ls, lw=1.7, zorder=4)
        s0 = np.sqrt(C0[:, k, k])
        a.errorbar(to, m0[:, k], yerr=s0, fmt='o' if k == 0 else 'D', ms=3.4, color=tk.colour('ink'), ecolor=tk.colour('ink'), elinewidth=.7, capsize=1.8, capthick=.7, zorder=5)
    a.set_xlim(0, 10.35); a.set_xlabel('Time'); a.set_ylabel('Population')
    k = np.argmin(abs(t - 3.1))
    a.annotate('prey', (t[k], m[k, 0] + .45), color=tk.text_colour('blue'), fontsize=fs('label'), weight='bold', ha='center', va='bottom')
    a.annotate('predator', (5.35, 5.72), color=tk.text_colour('vermillion'), fontsize=fs('label'), weight='bold', ha='right', va='bottom')
    s.panel_header(a, 'a', 'Mean and standard deviation, intensity 0.05')
    P = {g: load(f'predator_g{g}') for g in (0.025, 0.05, 0.1)}; N = {g: load(f'strong_noise_g{g}') for g in (0.15, 0.2)}
    X = [.025, .05, .1, .15, .2]
    deg1 = [P[g]['p1'][1] for g in X[:3]] + [N[g]['(17, 0, 0)/8']['cov'] for g in X[3:]]
    deg2 = [P[g]['p2'][1] for g in X[:3]] + [N[g]['(17, 17, 0)/8']['cov'] for g in X[3:]]
    B = load('strong_noise_boundary')['(17, 17, 0)']
    idioms.plot_convergence_loglog(b, [dict(x=X, y=deg1, label='1', colour='orange', marker='s', linestyle='--'), dict(x=X, y=deg2, label='2', colour='blue', marker='o', linestyle='-', linewidth=1.8)],
                                   labels='none', studio=s, xlabel='Noise intensity', ylabel='Covariance error (%)')
    b.axvspan(B['first_stop'], .36, facecolor=tk.tint('neutral', 12), lw=0, zorder=0, gid='sps:bg')
    b.set_xlim(.022, .36); b.set_ylim(.05, 2000); ticks(b, 'x', X); ticks(b, 'y', [.1, 1, 10, 100, 1000])
    b.annotate('degree 1', (.047, 38), color=tk.text_colour('orange'), fontsize=fs('label'), ha='right')
    b.annotate('degree 2', (.066, .62), color=tk.text_colour('blue'), fontsize=fs('label'), ha='left', weight='bold')
    b.annotate('solver\nstops', (.288, .085), color=tk.text_colour('neutral'), fontsize=fs('label'), ha='center', va='bottom', linespacing=1.05)
    s.panel_header(b, 'b', 'Error against noise intensity')
    return s, 'Figure_4'


for q in which:
    s, name = globals()['fig' + q]()
    rep = s.save_and_verify(OUT, name)
    print(name, str(rep)[:1800])
