"""Style, paths and small helpers shared by the figure scripts."""
import shutil, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from dotsearch import cost, effectualness, vt        # noqa: E402

DATA, OUT = ROOT / 'data', ROOT / 'figures' / 'output'; OUT.mkdir(exist_ok=True)
TEX = all(shutil.which(p) for p in ('latex', 'dvipng', 'gs'))          # without LaTeX: matplotlib's own math fonts
plt.rcParams.update({'text.usetex': TEX, 'font.family': 'serif', 'font.size': 9, 'axes.labelsize': 9.5, 'xtick.labelsize': 8.5,
                     'ytick.labelsize': 8.5, 'legend.fontsize': 8.5, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.7})
plt.rcParams.update({'font.serif': ['Computer Modern Roman'], 'text.latex.preamble': r'\usepackage{amssymb}'} if TEX else {'mathtext.fontset': 'cm'})

BLUE, BLACK, ORANGE, GRID = '#0072B2', '#222222', '#D55E00', '#d9d9d9'   # dot-search, IAS-HM, (2,2)-only bank
FAR = 1e-3                                   # false-alarm rate of all figures [1/s]
PER_DAY = cost.CORE_HOURS_PER_DAY            # us per sample -> core-hours per day of data
DOTSEARCH = r'\texttt{dot-search}' if TEX else 'dot-search'
IASHM = r'\texttt{IAS-HM}' if TEX else 'IAS-HM'
PERCENT = r'\%' if TEX else '%'
VT_LABEL = r'VT / VT$_{(2,2)\,\mathrm{bank}}$'
CPU_LABEL = r'CPU time per day of strain data [core-hours]'


def style(ax):
    ax.set_xscale('log'); ax.grid(axis='y', color=GRID, lw=0.4); ax.tick_params(direction='out', length=3)
    ax.spines[['top', 'right']].set_visible(False)


def point(ax, x, y, err=None, marker='o', color=BLUE, size=6, filled=True, z=5, face=None, **kw):
    ax.errorbar(x, y, yerr=err, fmt=marker, ms=size, color=color, mfc=face or (color if filled else 'white'),
                mec='white' if filled and not face and marker != '*' else color, mew=0.6 if filled else 1.0, capsize=2, lw=0.9, zorder=z, **kw)


def note(ax, text, x, y, dx=7, dy=0, ha='left', va='center', size=7.5, color=BLUE):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords='offset points', fontsize=size, color=color, ha=ha, va=va, linespacing=0.95)


def eff_1percent(e, search, select=None):
    """rho_opt^3-weighted 1% quantile of the effectualness, and its bootstrap error."""
    w = e['weight'] * (1 if select is None else select); x = e[f'eff_{search}']
    return effectualness.quantile(x, w), effectualness.quantile_error(x, w)


def load(kind, name):
    with np.load(DATA / kind / f'{name}.npz') as z:
        return {k: z[k] for k in z.files}


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{ext}', bbox_inches='tight', pad_inches=0.03, dpi=220)
    plt.close(fig); print('wrote', f'figures/output/{name}.pdf')
