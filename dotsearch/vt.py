"""Sensitive volume-time (VT) of a search at a fixed false-alarm rate (Sec. IV A and App. E of the paper).

Every comparison in the paper is made in the same way:

1. Each search assigns a detection statistic to every time sample.  We keep the largest value in every bin of
   256 samples (0.125 s); these are the background triggers in noise, and the recovered statistic of an injection.
2. The threshold of a search at false-alarm rate F is the statistic exceeded by F*T background bins, where T is the
   duration of the noise.  Each search has its own threshold, so extra freedom to fit noise is penalized.
3. An injection counts as detected if its statistic exceeds the threshold.  VT is the sum of the weights of the detected
   injections, w = rho_opt^3 (the volume in which this source is visible) times an importance weight for the SNR at
   which it was injected.
4. Uncertainties: bootstrap over noise segments and injections, with the same draws for both searches of a ratio.

An event file (data/vt_events/*.npz) holds, for each search s:
    noise_<s>, noise_<s>_chi2, noise_<s>_seg   background bins (only the loudest ones) without / with the
                                               signal-consistency test, and the noise segment of each bin
    inj_<s>, inj_<s>_chi2                      statistic of every injection (-inf: rejected by the energy cut)
and once per file: weight, nseg, T_seg [s], plus source parameters used to select sub-populations.
"""
import numpy as np

FARS = np.array([1e-2, 3e-3, 1e-3])      # false-alarm rates [1/s]; the paper quotes the last one


def load_events(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def subset(events, n_segments, n_injections):
    """The events of the first noise segments and injections only."""
    n = len(events['weight']); out = {k: v[:n_injections] if np.shape(v)[:1] == (n,) else v for k, v in events.items()}
    for s in searches(events):
        keep = events[f'noise_{s}_seg'] < n_segments
        out.update({k: events[k][keep] for k in (f'noise_{s}', f'noise_{s}_chi2', f'noise_{s}_seg')})
    return out | dict(nseg=n_segments)


def searches(events):
    """Names of the searches in an event file."""
    return [k[6:-4] for k in events if k.startswith('noise_') and k.endswith('_seg')]


def threshold(events, search, far, test=True, segments=None):
    """Statistic exceeded by far*T background bins; `segments` is a bootstrap draw of noise segments (default: all)."""
    noise = events[f'noise_{search}' + ('_chi2' if test else '')]
    seg = events[f'noise_{search}_seg']
    n = int(events['nseg'])
    if segments is None:
        segments = np.arange(n)
    copies = np.bincount(segments, minlength=n)[seg]          # how often each bin's segment was drawn
    order = np.argsort(noise)[::-1]
    rank = int(far * len(segments) * float(events['T_seg']))
    return noise[order][np.searchsorted(np.cumsum(copies[order]), rank, side='right')]


def detected_volume(events, search, far, test=True, select=None, segments=None, injections=None):
    """Sum of the weights of the injections above threshold (VT up to a constant common to all searches)."""
    w = events['weight'] if select is None else events['weight'] * select
    x = events[f'inj_{search}' + ('_chi2' if test else '')]
    if injections is not None:
        w, x = w[injections], x[injections]
    return np.sum(w * (x > threshold(events, search, far, test, segments)))


def vt_ratio(events, search, reference='b22', far=1e-3, test=True, select=None, n_boot=300, seed=0):
    """VT(search) / VT(reference) and its bootstrap standard deviation.

    test   : apply the signal-consistency (power chi^2) test to both searches
    select : boolean mask of injections (a sub-population); the thresholds do not depend on it
    """
    def ratio(**draw):
        a = detected_volume(events, search, far, test, select, **draw)
        return a / detected_volume(events, reference, far, test, select, **draw)
    rng = np.random.default_rng(seed); nseg, ninj = int(events['nseg']), len(events['weight'])
    boot = [ratio(segments=rng.integers(0, nseg, nseg), injections=rng.integers(0, ninj, ninj)) for _ in range(n_boot)]
    return ratio(), np.std(boot)
