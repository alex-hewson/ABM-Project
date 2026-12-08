"""
Volatility providers (docs/volatility_provider/decisions.md, D39): liquidity providers whose mean entry
depth follows the recent volatility of the mid-price, instead of the takers' hidden buy probability as
in Eq. 4 (paper Fig. 4).

Every volatility provider has the same settings, so the depth is worked out once per step and handed
to all of them, as Eq. 4's lambda(t) is. The volatility is measured by the volatility agent
(abm/measurement_agents.py, D47), which publishes R; volatility_depth below is the providers' rule that
turns R into a depth.

    one change          the mid-price now minus the mid-price k steps ago
    recent volatility   from the changes in the last W steps: their standard deviation ("std", as
                        Leal et al. 2016) or their mean absolute size ("abs", as Kaervik et al. 2018),
                        over a fixed window or a fading one with the same average age (W/2 steps)
    R                   recent volatility / its long-run average (a fading average with an average
                        age of long_memory/2 steps); about 1 in normal times
    depth               "widen":  lambda_0 * (1 + C * max(R - 1, 0))   (never closer than lambda_0)
                        "linear": lambda_0 * (1 + C * (R - 1))         (closer when quieter than usual)

Until W - k changes have been seen, R = 1 and the depth is lambda_0 (the providers behave like the
paper's, with a fixed depth). The fading averages are plain averages of everything so far until
1/count falls to their fading weight, so they settle quickly from the start of a run.
"""

from __future__ import annotations

from dataclasses import dataclass

from abm.agents.preis import LiquidityProvider

MIN_DEPTH = 1.0       # ticks; the depth never goes below this, so the exponential draw stays defined


@dataclass(frozen=True)
class VolatilitySettings:
    """The settings shared by every volatility provider (D39). measure, k, window, memory and long_memory
    are the volatility agent's (how R is measured); form and coupling are the providers' depth rule."""
    measure: str = "std"          # "std" (standard deviation) or "abs" (mean absolute change)
    k: int = 10                   # length of one change, in steps
    window: int = 100             # W: memory of the recent volatility, in steps
    memory: str = "fading"        # "fixed" window or "fading"
    long_memory: int = 5000       # memory of the long-run average, in steps
    form: str = "widen"           # "widen" or "linear"
    coupling: float = 1.0         # C

    def __post_init__(self):
        if self.measure not in ("std", "abs"):
            raise ValueError("measure must be 'std' or 'abs'")
        if self.memory not in ("fixed", "fading"):
            raise ValueError("memory must be 'fixed' or 'fading'")
        if self.form not in ("widen", "linear"):
            raise ValueError("form must be 'widen' or 'linear'")
        if self.k < 1 or self.window <= self.k:
            raise ValueError("k must be at least 1 and the window W longer than k")
        if self.long_memory < 2 or self.coupling < 0:
            raise ValueError("long_memory must be at least 2 and the coupling 0 or more")

    def describe(self) -> str:
        return (f"{self.measure}, k={self.k}, W={self.window} ({self.memory}), long-run {self.long_memory}, "
                f"{self.form}, C={self.coupling:g}")


def volatility_depth(settings: VolatilitySettings, lambda_0: float, ratio: float) -> float:
    """The volatility providers' rule (D39): their mean entry depth for a step, from the ratio R that
    the volatility agent published at the end of the step before (abm/measurement_agents.py, D47)."""
    excess = ratio - 1.0
    if settings.form == "widen":
        excess = max(excess, 0.0)
    return max(lambda_0 * (1.0 + settings.coupling * excess), MIN_DEPTH)


@dataclass
class VolatilityProvider(LiquidityProvider):
    """A liquidity provider whose mean entry depth is set each step by volatility_depth from the
    volatility agent's R (passed in as lambda_, as Eq. 4's lambda(t) is). Otherwise it is exactly the paper's provider: same chance
    to act, same side choice, same exponential draw of the depth. Kept as its own class so that the
    paper's LiquidityProvider, and every experiment that uses it, stays unchanged."""
