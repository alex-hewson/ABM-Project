"""
Tests for the Hurst estimator. Run with: python -m tests.test_hurst   (from the project root)

The estimator is checked against series where the answer is known exactly
(a straight line has H = 1) or approximately (a random walk has H = 0.5), plus
hand-worked RMS calculations and a slow pure-Python RMS kept here as a reference.

Multi-run averaging of H(delta tau) is not tested here: it's done by
experiments/run.py itself now (an earlier standalone analysis/average_hurst.py
did this before the runner existed; removed once the runner superseded it --
see docs/project_plan.md).
"""

import math
import random

import numpy as np

from analysis.hurst import log_spaced_taus, rms_at_lags, pooled_rms_at_lags, local_slopes


def check(label, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}")
    assert condition, f"FAILED: {label}"


def reference_rms(prices, tau):
    """RMS of p(t+tau) - p(t) over every t, written out plainly, to check the numpy version against."""
    diffs = [prices[t + tau] - prices[t] for t in range(len(prices) - tau)]
    return math.sqrt(sum(d * d for d in diffs) / len(diffs))


def random_walk(n_steps, seed=0):
    """Cumulative sum of IID +-1 steps: H = 0.5 at every lag."""
    rng = random.Random(seed)
    price, series = 0.0, [0.0]
    for _ in range(n_steps):
        price += 1.0 if rng.random() < 0.5 else -1.0
        series.append(price)
    return series


def test_rms_hand_worked():
    prices = [0, 1, 3, 6]
    rms = rms_at_lags(prices, [1, 2])
    # tau=1: diffs 1, 2, 3 -> sqrt((1 + 4 + 9) / 3)
    check("rms at tau=1", math.isclose(rms[0], math.sqrt(14 / 3)))
    # tau=2: diffs 3, 5 -> sqrt((9 + 25) / 2)
    check("rms at tau=2", math.isclose(rms[1], math.sqrt(17)))


def test_pooled_rms_never_spans_two_series():
    # tau=1: changes 1, 2 in the first series and 0 in the second -> sqrt((1 + 4 + 0) / 3). A change
    # across the gap (3 -> 10) would add 49.
    rms = pooled_rms_at_lags([[0, 1, 3], [10, 10]], [1, 2])
    check("tau=1 pools the changes of both series, none across the gap", math.isclose(rms[0], math.sqrt(5 / 3)))
    # tau=2: only the first series is long enough: change 3
    check("tau=2 uses only the series longer than the lag", math.isclose(rms[1], 3.0))
    check("NaN at a lag no series is longer than", np.isnan(pooled_rms_at_lags([[0, 1, 3]], [3])[0]))


def test_log_spaced_taus_properties():
    taus = log_spaced_taus(10, 10_000, 25)
    check("starts at min_tau and ends at max_tau", taus[0] == 10 and taus[-1] == 10_000)
    check("strictly increasing (sorted, no duplicates)", all(a < b for a, b in zip(taus, taus[1:])))
    # ratio between neighbours should be roughly constant in log space
    ratios = [b / a for a, b in zip(taus[10:], taus[11:])]
    check("roughly constant ratio between neighbours at the high end",
          max(ratios) / min(ratios) < 1.1)
    check("low-end rounding collisions are deduplicated",
          len(log_spaced_taus(1, 10, 30)) <= 10)


def test_hurst_of_straight_line_is_one():
    line = [float(t) for t in range(20_000)]
    taus = log_spaced_taus(10, 5_000, 15)
    hs = local_slopes(taus, rms_at_lags(line, taus))
    check("ballistic motion: H = 1 at every lag", np.allclose(hs, 1.0, atol=1e-9))


def test_hurst_of_random_walk_is_about_half():
    walk = random_walk(100_000, seed=1)
    taus = log_spaced_taus(10, 5_000, 20)
    hs = local_slopes(taus, rms_at_lags(walk, taus))
    # single runs are noisy at large lags (individual H values wander by ~0.1), hence a loose bound
    check(f"mean H {hs.mean():.3f} within 0.05 of 0.5", abs(hs.mean() - 0.5) < 0.05)


def test_rms_at_lags_matches_the_reference_implementation():
    walk = random_walk(3_000, seed=6)
    taus = [1, 2, 7, 50, 400]
    fast = rms_at_lags(walk, taus)
    slow = [reference_rms(walk, t) for t in taus]
    check("numpy RMS equals the pure-Python RMS at every lag", np.allclose(fast, slow))


def test_local_slopes_recover_a_known_power_law_including_the_ends():
    taus = np.array(log_spaced_taus(1, 10_000, 40))
    for exponent in (0.3, 0.5, 1.0):
        slopes = local_slopes(taus, taus ** exponent)
        check(f"RMS ~ tau^{exponent}: slope is {exponent} at every lag, first and last included",
              np.allclose(slopes, exponent))
    check("one slope per lag (no end points lost)", len(local_slopes(taus, taus)) == len(taus))


def test_local_slopes_end_points_are_one_sided():
    taus = np.array([1.0, 10.0, 100.0])
    values = np.array([1.0, 10.0, 1000.0])       # slope 1 between the first two lags, 2 between the last two
    slopes = local_slopes(taus, values)
    check("first lag uses the difference to its neighbour", np.isclose(slopes[0], 1.0))
    check("last lag uses the difference to its neighbour", np.isclose(slopes[-1], 2.0))
    check("interior uses the centred difference", np.isclose(slopes[1], 1.5))


def test_interior_slopes_are_centred_differences_of_the_reference_rms():
    walk = random_walk(20_000, seed=3)
    taus = log_spaced_taus(10, 2_000, 12)
    slopes = local_slopes(taus, rms_at_lags(walk, taus))
    logs = [(math.log10(t), math.log10(reference_rms(walk, t))) for t in taus]
    centred = [(logs[i + 1][1] - logs[i - 1][1]) / (logs[i + 1][0] - logs[i - 1][0]) for i in range(1, len(taus) - 1)]
    check("interior slopes equal centred differences worked out from the plain RMS", np.allclose(slopes[1:-1], centred))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\nAll tests passed.")
