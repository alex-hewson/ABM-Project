"""
Statistics read from the result files of experiments/run.py: the per-step statistics of Phase 1 and
the trials built on it (phase, value and momentum sweeps, plot.py). These are measured in steps, from
values run.py stores (RMS price changes, histograms of price changes, autocorrelations).

The comparison with the E-mini does not use these. It measures in trades, with analysis/stylised.py.

    hurst_curves, hurst_near             H from the stored RMS values
    approximate_kurtosis                 kurtosis from the stored histograms of price changes
    mean_stored_autocorrelation          mean of the stored autocorrelations (not the same as
                                         analysis.stylised.mean_autocorrelation, which works on
                                         trade-time segments)
"""

from __future__ import annotations

import numpy as np

from analysis.hurst import local_slopes
from experiments.run import DEPTH_AGENTS


def hurst_curves(runs, n_agents, price):
    """(lags, H per run) for one N_A: H derived per run from the stored RMS values, so the average
    over runs is an average of H (as in the paper), not an H of averaged RMS."""
    rs = [r for r in runs if r["n_agents"] == n_agents]
    if not rs:
        return None, None
    taus = rs[0]["taus"]
    return taus, np.array([local_slopes(taus, r["rms"][price]) for r in rs])


def hurst_near(taus, h_mean, target):
    """H at the stored lag closest to target (None if the lags do not reach that far)."""
    if target > taus[-1] * 1.5:
        return None
    return float(h_mean[int(np.argmin(np.abs(np.log(taus) - np.log(target))))])


def approximate_kurtosis(runs, bin_edges, price, tau, n_agents=DEPTH_AGENTS):
    """Kurtosis of the signed increments (3 for a Gaussian), from the binned |Delta p| counts, for the
    runs at n_agents (500 by default). Only approximate, since every increment is placed at its bin centre."""
    counts = sum(r["return_counts"][price][tau] for r in runs if r["n_agents"] == n_agents).astype(float)
    centres = np.sqrt(bin_edges[:-1] * bin_edges[1:])
    p = counts / counts.sum()
    return (p * centres ** 4).sum() / (p * centres ** 2).sum() ** 2


def mean_stored_autocorrelation(runs, n_agents, price, kind):
    """Mean over runs of the stored autocorrelation ("signed" or "absolute") at one N_A, or None if
    the file has none (it was made before they were stored)."""
    rows = [r["autocorr"][price][kind] for r in runs
            if r["n_agents"] == n_agents and price in (r.get("autocorr") or {})]
    return np.nanmean(rows, axis=0) if rows else None
