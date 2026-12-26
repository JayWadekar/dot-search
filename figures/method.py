"""Fig. 6: the approximations behind the library statistic."""
import json
import numpy as np
from common import BLACK, BLUE, DATA, DOTSEARCH, GRID, ORANGE, PERCENT, PER_DAY, TEX, effectualness, plt, save

YELLOW, GREEN = '#E69F00', '#009E73'


def basis_spectra(ax, d):
    """(a) The singular values of the training signals fall quickly: a few hundred vectors span all signals of a region."""
    for key, label, c, ls in [('BBH7_P', 'BBH-7, precessing', BLUE, ':'), ('BBH4_P', 'BBH-4, precessing', BLUE, '--'),
                              ('BBH2_P', 'BBH-2, precessing', BLUE, '-'), ('BBH2_E', 'BBH-2, eccentric', GREEN, '-')]:
        ax.semilogy(np.arange(1, 401), d[f'lam_{key}'], color=c, ls=ls, lw=1.3, label=label)
    ax.axvline(100, color=BLACK, lw=0.7, alpha=0.5); ax.text(96, 3e-9, r'$N_\mathrm{SVD} = 100$', fontsize=8, ha='right')
    ax.set(xlim=(0, 300), ylim=(1e-10, 1), xlabel=r'basis index $k$', ylabel=r'$\sigma_k^2 / \sum_j \sigma_j^2$'); ax.set_title('SVD singular values', fontsize=10)
    ax.legend(frameon=False, loc='upper right', handlelength=2.2, fontsize=8)


def effective_harmonics(ax, d):
    """(b) The 42 mode vectors of a library point are nearly linearly dependent: 5 harmonics for aligned spins, ~8 with precession."""
    r = np.arange(1, 21)
    for key, label, c, marker, x in [('P', 'precessing', BLUE, 'o', 8), ('Z', 'aligned spins', YELLOW, 's', 5)]:
        R = np.clip(d[f'resid_{key}'], 1e-12, None); ax.fill_between(r, *np.quantile(R, [0.1, 0.9], axis=0), color=c, alpha=0.18, lw=0)
        ax.semilogy(r, np.median(R, 0), color=c, marker=marker, ms=3, lw=1.3, label=label); ax.axvline(x, color=c, lw=0.8, ls='--')
        ax.text(x + 0.4, 3e-1, rf'$r = {x}$', fontsize=8, color=c, va='top')
    ax.set(xlim=(0.5, 16.5), ylim=(1e-8, 1), xlabel=r'effective number of harmonics $r$', ylabel='residual power')
    ax.set_title('Effective number of harmonics (BBH-2)', fontsize=10); ax.legend(frameon=False, loc='lower left', fontsize=8)


def two_stages(ax):
    """(c) The energy cut and the local marginalization lower the cost by four orders of magnitude at nearly the same VT."""
    with open(DATA / 'results' / 'energy_cut_settings.json') as f:
        s = json.load(f)['figure_6c']
    x = lambda k: s[k]['cost_us'] * PER_DAY; y = lambda k: s[k]['vt'][2]; ps = ['0.01', '0.003', '0.001', '0.0001']
    ax.plot(x('full'), 1, 'D', color=BLACK, ms=5, zorder=4); ax.text(x('full') / 1.7, 1.0, 'full\nstatistic', fontsize=8, ha='right', va='center')
    for kind, c, m in [('global', BLUE, 'o'), ('local', ORANGE, 's')]:
        ax.plot([x(f'{p}, {kind}') for p in ps], [y(f'{p}, {kind}') for p in ps], m + '-', color=c, ms=4, lw=1.1, label=f'SVD energy cut + {kind} marg.')
    for p, text, dy in [('0.01', '$p = 10^{-2}$', 0.006), ('0.001', '$10^{-3}$', -0.006), ('0.0001', '$10^{-4}$', -0.006)]:
        up = dy > 0; k = f'{p}, global'; ax.text(x(k) * (1 if up else 1.25), y(k) + dy, text, fontsize=7.5, color=BLUE, ha='center' if up else 'left', va='bottom' if up else 'top')
    k = '0.001, local'; ax.plot(x(k), y(k), '*', color=ORANGE, ms=11, mec=BLACK, mew=0.5, zorder=5); ax.text(1.05 * PER_DAY, y(k) + 0.013, DOTSEARCH, fontsize=8, va='bottom')
    ax.set(xscale='log', xlim=(0.8 * PER_DAY, 4e4 * PER_DAY), ylim=(0.9, 1.02), xlabel='CPU time per day of data [core-hours]', ylabel='relative VT')
    ax.set_title('Two-stage statistic (BBH-2, precessing)', fontsize=10); ax.legend(frameon=False, loc='lower right', fontsize=8)


def local_marginalization(ax, d):
    """(d) Share of the likelihood, summed over the library, that the m points nearest to theta_star hold."""
    m, share, w = d['ms'], np.exp(-d['dl'] / 2), d['inj_w']
    for q, ls, label in [(0.5, 's-', 'median'), (0.1, '--', f'10{PERCENT} quantile')]:
        ax.semilogx(m, [effectualness.quantile(share[:, i], w, q) for i in range(len(m))], ls, color=ORANGE, ms=3.5, lw=1.3 if q == 0.5 else 0.9, label=label)
    ax.axvline(64, color=BLACK, lw=0.7, alpha=0.6); ax.text(58, 0.97, '$m = 64$', fontsize=8, ha='right', va='top')
    ax.axvline(m[-1], color=BLACK, lw=0.7, ls=':', alpha=0.6); ax.text(m[-1] / 1.12, 0.06, r'$N_\theta$', fontsize=8, ha='right')
    ax.set(xlim=(1, 6000), ylim=(0, 1.03), xlabel=r'nearest intrinsic library points $m$', ylabel='fraction of likelihood')
    ax.set_title('Local marginalization', fontsize=10); ax.legend(frameon=False, loc='lower right', bbox_to_anchor=(1.0, 0.1), fontsize=8)


if __name__ == '__main__':
    with np.load(DATA / 'results' / 'method_figure.npz') as z:
        d = {k: z[k] for k in z.files}
    fig, A = plt.subplots(2, 2, figsize=(7.0, 4.9)); fig.subplots_adjust(hspace=0.42, wspace=0.3)
    for ax, letter in zip(A.flat, 'abcd'):
        ax.text(-0.16, 1.04, rf'\textbf{{({letter})}}' if TEX else f'({letter})', transform=ax.transAxes, fontsize=10, va='bottom'); ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    basis_spectra(A[0, 0], d); effective_harmonics(A[0, 1], d); two_stages(A[1, 0]); local_marginalization(A[1, 1], d); save(fig, 'fig06_method')
