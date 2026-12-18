"""
Hurst exponent estimation, following Preis et al. (2006):

    <(Delta p)^2>^(1/2) (Delta_tau) ~ Delta_tau ^ H

i.e. the RMS of price changes over lag Delta_tau scales as Delta_tau^H.
H(Delta_tau) is reported as a curve (local slope in log-log space at each
lag), not a single global fit -- that's what produces the characteristic
shape in the paper's Fig 2c (anti-persistent at short lags, rising to 0.5
at long lags).

Two steps, kept apart so that H can be worked out again later without re-simulating:
    rms_at_lags / pooled_rms_at_lags    the RMS price change at each lag (stored in result files)
    local_slopes                        H at each lag, from those RMS values

The checks against series with a known H (a straight line has H = 1, a random walk H = 0.5) are in
tests/test_hurst.py.
"""

from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np


def log_spaced_taus(min_tau: int, max_tau: int, n_points: int) -> List[int]:
    """
    Lags spaced evenly in log-space rather than linear space. This matters
    because H(Delta_tau) is plotted on a log-x axis (paper's Fig 2c uses
    the range 10^1 to 10^5): linearly spaced lags would crowd all the
    points at the low end and waste most of them past tau=10000.
    Deduplicated and sorted, since rounding can collide at the low end.
    """
    log_min, log_max = math.log10(min_tau), math.log10(max_tau)
    raw = [10 ** (log_min + i * (log_max - log_min) / (n_points - 1)) for i in range(n_points)]
    taus = sorted(set(int(round(t)) for t in raw if t >= 1))
    return taus


def pooled_rms_at_lags(series: Sequence[Sequence[float]], taus: Sequence[int]) -> np.ndarray:
    """RMS of p(t+tau) - p(t) for each lag in taus, over every t in every series. A change never
    spans two series (each is a stretch with no gap inside it, e.g. one run or one trading session).
    NaN at a lag that no series is longer than."""
    arrays = [np.asarray(p, dtype=float) for p in series]
    rms = []
    for tau in taus:
        parts = [p[tau:] - p[:-tau] for p in arrays if len(p) > tau]
        changes = np.concatenate(parts) if parts else np.empty(0)
        rms.append(np.sqrt(np.mean(changes ** 2)) if len(changes) else np.nan)
    return np.array(rms)


def rms_at_lags(prices: Sequence[float], taus: Sequence[int]) -> np.ndarray:
    """RMS of p(t+tau) - p(t) over all valid t, for each lag in taus, for one series."""
    return pooled_rms_at_lags([prices], taus)


def local_slopes(taus: Sequence[float], values: Sequence[float]) -> np.ndarray:
    """d ln(values) / d ln(taus) at every lag: the centred difference between neighbouring lags
    inside the range, and a one-sided difference at the first and last lag, so H is defined over the
    whole range instead of losing an end point on each side."""
    x = np.log(np.asarray(taus, dtype=float))
    y = np.log(np.asarray(values, dtype=float))
    slopes = np.empty_like(y)
    slopes[1:-1] = (y[2:] - y[:-2]) / (x[2:] - x[:-2])
    slopes[0] = (y[1] - y[0]) / (x[1] - x[0])
    slopes[-1] = (y[-1] - y[-2]) / (x[-1] - x[-2])
    return slopes
