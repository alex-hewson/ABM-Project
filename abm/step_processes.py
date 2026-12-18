"""
Step processes (D48): everything that happens once per step apart from the trading agents acting,
the cancellations and the measurement agents observing.

Each process has two calls, made by the simulation loop:
    start_of_step(conditions, book, step)   before anyone acts: fills its part of the Conditions
                                            (abm/agents/base.py) that the trading agents read
    after_trading(book, t, step)            after the takers: moves on to the next step, or places
                                            an outside order
and keeps its own record for the results.

Two kinds of process:
  inputs from outside the market, which do not depend on the price:
    TakerFlow       the takers' shared buy probability q(t), a random walk (buy_probability.py; Fig. 3)
    TrueValue       the asset's true value seen by the value traders, a random walk (D30)
    News            jumps of the true value at random times (D32)
    ShockOrder      one large market order at a given step
    PoissonTrader   market orders at random times, larger the longer since the last (D34)
  rules that turn the state of the market into what the agents are told:
    Eq4Depth            the providers' lambda(t) from q(t) (Eq. 4; Fig. 4)
    VolatilityDepth     the volatility providers' lambda(t) from the volatility agent's R (D39)
    MomentumChances     the momentum traders' buy chances from the trend agent's moves (D31)

The simulation calls the processes in a fixed order (see run_simulation): TrueValue, News, TakerFlow,
the depth rule, MomentumChances, ShockOrder, PoissonTrader. At the start of a step the depth rule must
come after TakerFlow (Eq. 4 reads q(t)); after trading, the true value's step must come before
TakerFlow's, since both draw from the main random numbers. The order is the one of the loop before
D48, so every run is the same as before.
"""
from __future__ import annotations

import random
from typing import List, Optional

import numpy as np

from abm.agents.base import Conditions
from abm.agents.momentum_trader import MomentumBuyChances
from abm.agents.volatility_provider import VolatilitySettings, volatility_depth
from abm.buy_probability import SideProbability
from abm.measurement_agents import TrendAgent, VolatilityAgent
from abm.orderbook import OrderBook, Side

SHOCK_AGENT_ID = -1    # agent_id on the shock's orders, so its trades can be told apart
POISSON_AGENT_ID = -2  # agent_id on the Poisson trader's orders


class StepProcess:
    """A process that does nothing; each process below fills in the calls it needs."""

    def start_of_step(self, conditions: Conditions, book: OrderBook, step: int) -> None:
        pass

    def after_trading(self, book: OrderBook, t: int, step: int) -> None:
        pass


# --------------------------------------------------------------------------------------------- #
# Inputs from outside the market
# --------------------------------------------------------------------------------------------- #

class TakerFlow(StepProcess):
    """The takers' shared buy probability q(t) (asymmetric order flow, paper Fig. 3). Each step's takers
    use flow.q; it then advances, so the first step uses its starting value (1/2). Records q(t)."""

    def __init__(self, flow: SideProbability, rng: random.Random, n_steps: int):
        self.flow = flow
        self.rng = rng                       # the main random numbers of the run
        self.series = np.empty(n_steps)

    def start_of_step(self, conditions: Conditions, book: OrderBook, step: int) -> None:
        conditions.q = self.flow.q

    def after_trading(self, book: OrderBook, t: int, step: int) -> None:
        self.series[step] = self.flow.q
        self.flow.advance(self.rng)          # next step's value


class TrueValue(StepProcess):
    """The asset's true value (D30). It starts where the pre-opening left the market (the start price
    if the book still has no midpoint) and does not depend on the price after that. After the takers
    of each step it moves by a normally distributed step with standard deviation `step_sd` ticks
    (short-term uncertainty; 0 means none). Records the value used in each step."""

    def __init__(self, start_price: int, step_sd: float, rng: random.Random, n_steps: int):
        self.start_price = start_price
        self.step_sd = step_sd
        self.rng = rng                       # the main random numbers of the run
        self.value: Optional[float] = None
        self.series = np.empty(n_steps)

    def start_of_step(self, conditions: Conditions, book: OrderBook, step: int) -> None:
        if self.value is None:               # first step: the end of the pre-opening
            mid = book.mid_price()
            self.value = float(self.start_price) if mid is None else mid
        self.series[step] = self.value
        conditions.true_value = self.value

    def after_trading(self, book: OrderBook, t: int, step: int) -> None:
        if self.step_sd > 0:
            self.value += self.rng.gauss(0.0, self.step_sd)     # next step's true value


class News(StepProcess):
    """News (D32): with the same chance each step, the true value jumps by a random size around `jump`
    ticks (normally distributed with standard deviation `spread`, absolute value taken), up or down
    with equal chance. It happens after the takers, so value traders act on it from the next step.
    News has its own random numbers. Records the steps and the jumps."""

    def __init__(self, true_value: TrueValue, chance: float, jump: float, spread: float, rng: random.Random):
        self.true_value = true_value
        self.chance = chance
        self.jump = jump
        self.spread = spread
        self.rng = rng                       # news' own random numbers
        self.steps: List[int] = []
        self.jumps: List[float] = []

    def after_trading(self, book: OrderBook, t: int, step: int) -> None:
        if self.rng.random() < self.chance:
            jump = abs(self.rng.gauss(self.jump, self.spread)) * self.rng.choice((1, -1))
            self.true_value.value += jump
            self.steps.append(step)
            self.jumps.append(jump)


class ShockOrder(StepProcess):
    """One large market order of `size` units on `side`, placed after the takers of step `at_step`
    (see Shock in simulation.py). It uses no random numbers. Records how many units found nothing left
    to trade against."""

    def __init__(self, at_step: int, size: int, side: Side):
        self.at_step = at_step
        self.size = size
        self.side = side
        self.unfilled = 0

    def after_trading(self, book: OrderBook, t: int, step: int) -> None:
        if step == self.at_step:
            traded_before = book.volume_traded
            book.submit_market_order(self.side, t, agent_id=SHOCK_AGENT_ID, quantity=self.size)
            self.unfilled = self.size - (book.volume_traded - traded_before)   # above 0 if that side ran out


class PoissonTrader(StepProcess):
    """The Poisson trader (D34): an outside trader that, with chance `chance` each step, places one
    market order after the takers. Its size is `rate` units per step since its last order (since step 0
    for the first), rounded, at least 1, and it buys or sells with equal chance. It has its own random
    numbers. Records each order's step, size (+ buy, - sell) and unfilled units."""

    def __init__(self, chance: float, rate: float, rng: random.Random):
        self.chance = chance
        self.rate = rate
        self.rng = rng                       # the Poisson trader's own random numbers
        self.last = 0                        # step of its last order (start: step 0)
        self.steps: List[int] = []
        self.sizes: List[int] = []
        self.unfilled: List[int] = []

    def after_trading(self, book: OrderBook, t: int, step: int) -> None:
        if self.rng.random() < self.chance:
            size = max(1, round(self.rate * (step - self.last)))
            side = Side.BID if self.rng.random() < 0.5 else Side.ASK
            traded_before = book.volume_traded
            book.submit_market_order(side, t, agent_id=POISSON_AGENT_ID, quantity=size)
            self.steps.append(step)
            self.sizes.append(size if side is Side.BID else -size)
            self.unfilled.append(size - (book.volume_traded - traded_before))
            self.last = step


# --------------------------------------------------------------------------------------------- #
# Rules that turn the state of the market into what the agents are told
# --------------------------------------------------------------------------------------------- #

class Eq4Depth(StepProcess):
    """The providers' mean entry depth from the order-flow imbalance (paper Eq. 4, Fig. 4):
        lambda(t) = lambda_0 * (1 + |q(t) - 1/2| / q_rms * coupling)
    with q(t) this step's buy probability of the takers (set by TakerFlow just before). Records lambda(t)."""

    def __init__(self, lambda_0: float, q_rms: float, coupling: float, n_steps: int):
        self.lambda_0 = lambda_0
        self.q_rms = q_rms
        self.coupling = coupling
        self.series = np.empty(n_steps)

    def start_of_step(self, conditions: Conditions, book: OrderBook, step: int) -> None:
        lam = self.lambda_0 * (1 + abs(conditions.q - 0.5) / self.q_rms * self.coupling)
        conditions.lambda_ = lam
        self.series[step] = lam


class VolatilityDepth(StepProcess):
    """The volatility providers' mean entry depth (D39), from the ratio R that the volatility agent
    published at the end of the step before (volatility_depth in abm/agents/volatility_provider.py).
    Records lambda(t)."""

    def __init__(self, settings: VolatilitySettings, lambda_0: float, volatility_agent: VolatilityAgent,
                 n_steps: int):
        self.settings = settings
        self.lambda_0 = lambda_0
        self.volatility_agent = volatility_agent
        self.series = np.empty(n_steps)

    def start_of_step(self, conditions: Conditions, book: OrderBook, step: int) -> None:
        lam = volatility_depth(self.settings, self.lambda_0, self.volatility_agent.ratio)
        conditions.lambda_ = lam
        self.series[step] = lam


class MomentumChances(StepProcess):
    """The momentum traders' chance of buying in this step, for each order of trader, from the moves
    the trend agent published at the end of the step before (MomentumBuyChances in
    abm/agents/momentum_trader.py)."""

    def __init__(self, trend_agent: TrendAgent, chances: MomentumBuyChances):
        self.trend_agent = trend_agent
        self.chances = chances

    def start_of_step(self, conditions: Conditions, book: OrderBook, step: int) -> None:
        full = self.trend_agent.full
        conditions.momentum_buy_chance = self.chances.update(self.trend_agent.moves, full)
