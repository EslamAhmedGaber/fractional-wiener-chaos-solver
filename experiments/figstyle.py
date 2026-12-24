"""Plain-matplotlib stand-in for the layout tool used for the printed figures: same data, colours and sizes, simpler placement."""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

HEX = dict(blue='#0072B2', orange='#BA7E00', green='#009E73', purple='#A5608A', vermillion='#D55E00', grey='#6E7781', neutral='#57606A', ink='#1F2328', paper='#FFFFFF')
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'mathtext.fontset': 'cm', 'font.family': 'serif', 'pdf.fonttype': 42})


class TOKENS:
    colour = stroke = text_colour = staticmethod(lambda n: HEX[n])
    line = staticmethod(lambda k: dict(thin=.5, normal=.7, strong=1.05, focus=1.45)[k])
    tint = staticmethod(lambda n, p: tuple(1 - (1 - c) * p / 100 for c in to_rgb(HEX[n])))


fs = lambda role: 7
def despine(ax):
    ax.spines[['top', 'right']].set_visible(False)
def clean_grid(ax, axis='both', minor=False):
    ax.grid(True, axis=axis, color='#E3E7EB', lw=.4); ax.set_axisbelow(True)


class StudioFigure:
    def __init__(self, preset=None, height_mm=60):
        self.fig = plt.figure(figsize=(164.5 / 25.4, height_mm / 25.4), layout='constrained')
    def grid(self, r, c, width_ratios=None):
        return self.fig.add_gridspec(r, c, width_ratios=width_ratios)
    def add_ax(self, cell):
        return self.fig.add_subplot(cell)
    def panel_header(self, ax, letter, title):
        ax.set_title(f'({letter}) {title}', loc='left', fontsize=8, weight='bold')
    def add_key(self, handles, labels, where='bottom', ncol=3):
        self.fig.legend(handles, labels, loc='outside lower center', ncol=ncol, frameon=False, fontsize=7)
    def save_and_verify(self, out, name):
        os.makedirs(out, exist_ok=True)
        self.fig.savefig(os.path.join(out, name + '.pdf'), metadata={'CreationDate': None}); plt.close(self.fig)
        return 'saved'


class idioms:
    @staticmethod
    def plot_convergence_loglog(ax, series, labels=None, studio=None, xlabel='', ylabel=''):
        despine(ax); clean_grid(ax); ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        for s in series:
            ax.plot(s['x'], s['y'], color=HEX[s['colour']], marker=s['marker'], ls=s['linestyle'], lw=s.get('linewidth', 1.2), ms=4, mec='white', mew=.5)
