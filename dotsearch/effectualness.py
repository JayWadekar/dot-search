"""Weighted quantiles of the effectualness (the match of a signal with the best template of a search)."""
import numpy as np


def quantile(eff, weight, q=0.01):
    """q-quantile of the effectualness, weighting each signal by its detectable volume rho_opt^3."""
    o = np.argsort(eff); c = np.cumsum(weight[o]) / np.sum(weight)
    return eff[o][np.searchsorted(c, q)]


def quantile_error(eff, weight, q=0.01, n_boot=300, seed=0):
    """Bootstrap standard deviation of the quantile over the test signals."""
    draws = np.random.default_rng(seed).choice(len(eff), (n_boot, len(eff)))
    return np.std([quantile(eff[d], weight[d], q) for d in draws])
