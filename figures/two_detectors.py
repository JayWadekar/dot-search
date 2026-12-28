"""Fig. 8: idealized search with two detectors (App. I), precessing signals in BBH-2, without the signal-consistency test.

A signal is often weak in one of the detectors, so a network needs a looser energy cut than a single detector.  We show three
cuts, which pass a fraction p of the noise samples in each detector.  The coherent statistic, Eq. (I1), is evaluated only for
candidates whose sum of the two single-detector dot-search statistics exceeds 8.
"""
import numpy as np
from common import BLUE, DOTSEARCH, FAR, GRID, ORANGE, VT_LABEL, cost, load, note, plt, point, save, vt

# Each candidate is evaluated at 17 time samples, at up to 128 library points and 4096 orientation draws
SAMPLES, POINTS, DRAWS, SAMPLE_RATE, MIN_SUM = 17, 128, 4096, 2048, 8.0


def results(ev, far=FAR):
    """For each fraction p: (p, cost of the two single-detector searches, cost of the coherent stage [us per sample],
    (VT ratio, error) of the coherent statistic, the same for the sum of the single-detector statistics); cost of the bank."""
    T = float(ev['T_noise']); base = {k: ev[k] for k in ('weight', 'nseg', 'noise_b22', 'noise_b22_seg', 'inj_b22')}; base['T_seg'] = T / int(ev['nseg']); out = []
    for p in ev['p']:
        total, coherent, seg, inj = (ev[f'{k}_{p}'] for k in ('noise_sum', 'noise_coherent', 'noise_seg', 'inj_sum'))
        first = 2 * cost.dot_search(**dict(cost.SEARCHES['bbh2_precessing'], p=p))['total']; second = len(total) / T * SAMPLES * POINTS * DRAWS * cost.ORIENTATION / SAMPLE_RATE
        e = dict(base, noise_x=coherent, noise_x_seg=seg, inj_x=np.where(inj >= MIN_SUM, ev['inj_coherent'], -np.inf)); s = dict(base, noise_x=total, noise_x_seg=seg, inj_x=inj)
        out.append((p, first, second, vt.vt_ratio(e, 'x', far=far, test=False), vt.vt_ratio(s, 'x', far=far, test=False)))
    return out, 2 * cost.template_bank(cost.N_BANK['bbh2'])


if __name__ == '__main__':
    runs, bank = results(load('vt_events', 'bbh2_two_detectors')); fig, ax = plt.subplots(figsize=(3.4, 2.35)); x = [r[1] + r[2] for r in runs]; y = [r[3][0] for r in runs]
    ax.plot(x, y, '-', color=BLUE, lw=1.0, zorder=3)
    for k, r in enumerate(runs):
        point(ax, x[k], *r[3], size=6.5 if k == 0 else 4); note(ax, f'$p={r[0]:g}$', x[k], y[k] + r[3][1], 0, 3, 'center', 'bottom', 7)
        print('p %g: cost %.2f + %.2f us, coherent %.3f +- %.3f, sum %.3f +- %.3f' % (*r[:3], *r[3], *r[4]))
    note(ax, 'coherent\n' + DOTSEARCH, x[0], y[0], 7, 0, size=8)
    point(ax, runs[0][1], *runs[0][4], filled=False); note(ax, 'sum of single-detector\n' + DOTSEARCH + ' statistics', runs[0][1], runs[0][4][0] - runs[0][4][1], 0, -3, 'center', 'top')
    point(ax, bank, 1, None, 's', ORANGE, 5.8); note(ax, 'coincident\n$(2,2)$-only\ntemplate bank', bank, 1, 0, -5, 'center', 'top', color=ORANGE)
    ax.set(xscale='log', xlim=(3, 70), ylim=(0.86, 1.2), ylabel=VT_LABEL, xlabel=r'compute per output sample [$\mu$s, 1 core]'); ax.grid(axis='y', color=GRID, lw=0.4)
    ax.set_xticks([3, 10, 30], ['3', '10', '30']); ax.spines[['top', 'right']].set_visible(False); ax.set_title('Two detectors, precessing + higher harmonics, BBH-2', fontsize=8, pad=4)
    save(fig, 'fig08_two_detectors')
