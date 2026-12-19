"""
Simulation loop for the Preis et al. (2006) order book model.

Wires together the trading agents (abm/agents/), the step processes (abm/step_processes.py) and the
measurement agents (abm/measurement_agents.py) around the OrderBook matching engine (orderbook.py).
Cancellation also happens here, as a book-level sweep with probability delta per order once per step
(as in the paper), since it isn't agent behaviour (an agent can't cancel another's resting order).

The paper's Eq. 1, with
  N(t)   the total number of resting orders
  alpha  the chance that a liquidity provider submits a limit order in a step
  N_A    the number of liquidity providers (equal to the number of takers in the simple model)
  delta  the chance that a resting order is cancelled in a step
  mu     the chance that a liquidity taker submits a market order in a step

N(t+1) = (N(t) + alpha*N_A) - (N(t) + alpha*N_A)*delta - mu*N_A

follows from this order within each step (D48):
  0. The step processes fill in the step's Conditions (q(t), lambda(t), the true value, the momentum
     buy chances): what the trading agents are told.
  1. Providers act (submit limit orders).
  2. Cancellation sweep over all resting orders (including this step's new ones).
  3. Takers act (submit market orders), with the value and momentum traders.
  4. The step processes move on: the true value's step and any news, q(t) advances, and any shock or
     Poisson trader's order.
  5. The measurement agents observe the book (D47).

This ordering is what makes the equilibrium depth match the paper's Eq. 2-3. A freshly placed order
can be cancelled in the step it was created, and takers only see the book after cancellation.

Two clocks: `t` counts every step from the start of the pre-opening; it is the timestamp on orders and
decides agents' turns. `step` counts from 0 at the first step after the pre-opening (step = t -
pre_opening_steps); the measurement agents, the step processes and every recorded series use it.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

from abm.orderbook import OrderBook, Side, OrderResult
from abm.agents.base import Conditions
from abm.agents.preis import LiquidityProvider, LiquidityTaker, AgentType
from abm.agents.value_trader import ValueTrader, draw_value_shift
from abm.agents.momentum_trader import MomentumTrader, MomentumBuyChances
from abm.buy_probability import SideProbability
from abm.agents.order_splitting import HiddenOrders, SplittingSettings, SplittingTaker
from abm.agents.placement import DistanceSampler, PlacementCounts, PlacementSettings, PlacingProvider
from abm.agents.volatility_provider import VolatilityProvider, VolatilitySettings
from abm.measurement_agents import (EventRecorder, EventSummariser, MidPriceAgent, QueueAgent, QuoteTape, TrendAgent,
                                    VolatilityAgent)
from abm.step_processes import (SHOCK_AGENT_ID, POISSON_AGENT_ID, Eq4Depth, MomentumChances, News,  # noqa: F401
                                PoissonTrader, ShockOrder, StepProcess, TakerFlow, TrueValue, VolatilityDepth)
from abm.turns import Phase


@dataclass
class Shock:
    """One large market order injected into a run, to study how the book recovers afterwards.

    It is a single market order of `size` units, submitted at the end of step `step` (after that
    step's takers). It takes the best price first, then the next, so it eats into the book from the
    best price outwards.
    side = Side.ASK is a sell (the price falls), Side.BID is a buy (the price rises).
    step counts from 0 = first step after the pre-opening."""
    step: int
    size: int
    side: Side = Side.ASK


@dataclass
class SimulationResult:
    """Everything recorded in a run, for inspection and plots."""
    mid_price_series: List[Optional[float]]   # one entry per step (post pre-opening)
    total_orders_series: List[int]             # number of resting orders at the end of each step
    n_match_failures: int                       # market orders of takers and momentum traders not filled completely
    n_trades: int
    book: OrderBook                              # final book state, for further inspection

    # dict below describes the order book's average shape: how many orders sit at each distance from the
    # midpoint (not raw price / dist from centre), averaged over many points in time during the run (see
    # depth_record_from below).

    #This dict holds a running total (sum) of orders at each distance, from various snapshots taken by depth_record_from.
    #An average is calculated at the end by dividing this sum by number of snapshots taken (n_depth_snapshots)
    #This avg is the paper's <N(p-p_m)> in fig. 2b

    #Each key in the dict is a half distance (so a price 0.5 away is 1 key away). 
    #Doubling of the price to get the key avoids floats.  midpoint key = 2*price - (best_bid + best_ask)  (bids and asks are integers)
    #Negative entry is a bid, positive is an ask.
    depth_profile_sum: Dict[int, int] = field(default_factory=dict)
    n_depth_snapshots: int = 0
    
    # Per-step summaries of the trade prices in that step ("first", "last", "median", "mean"), with NaN
    # for steps with no trade. Filled only if run_simulation(record_trade_prices=True). The median of an
    # even number of trades is the upper of the two middle values. See analysis/prices.py.
    trade_price_steps: Dict[str, np.ndarray] = field(default_factory=dict)

    # The buy probability q_taker used by that step's takers, one entry per step. Filled only if
    # run_simulation was given a taker_flow (asymmetric order flow); empty otherwise.
    q_taker_series: np.ndarray = field(default_factory=lambda: np.empty(0))
    # The providers' mean entry depth lambda(t) used in each step. Filled only if run_simulation was
    # given a depth_coupling above 0 (Eq. 4, paper Fig. 4) or volatility providers; empty otherwise.
    lambda_series: np.ndarray = field(default_factory=lambda: np.empty(0))

    # The state of each side of the book at the end of every step. Filled only if
    # run_simulation(record_sides=True); empty otherwise. Best prices are NaN while that side is empty.
    best_bid_series: np.ndarray = field(default_factory=lambda: np.empty(0))
    best_ask_series: np.ndarray = field(default_factory=lambda: np.empty(0))
    n_bids_series: np.ndarray = field(default_factory=lambda: np.empty(0))     # resting buy orders
    n_asks_series: np.ndarray = field(default_factory=lambda: np.empty(0))     # resting sell orders
    bid_volume_series: np.ndarray = field(default_factory=lambda: np.empty(0))  # resting units, buy side
    ask_volume_series: np.ndarray = field(default_factory=lambda: np.empty(0))  # resting units, sell side
    best_bid_size_series: np.ndarray = field(default_factory=lambda: np.empty(0))   # resting units at the best bid
    best_ask_size_series: np.ndarray = field(default_factory=lambda: np.empty(0))   # resting units at the best ask
    # Every trade in order (filled only if run_simulation(record_trades=True)): the step it happened in
    # and its price. A trade is one fill between two orders, as in the order book.
    trade_steps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    trade_prices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    # The mid-price in the book just before each of those trades (NaN if one side was empty), as the
    # last quote before a trade in real data: the per-trade mid-price of the statistics (D41, D43).
    trade_mids: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Also for each of those trades (D49): its size in units, the side of the incoming order (+1 buy,
    # -1 sell) and that order's id (the fills of one order share it), and the rest of the quote just
    # before it: the spread (NaN if one side was empty) and the units at the best bid and ask (0 for an
    # empty side).
    trade_sizes: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    trade_sides: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    trade_orders: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    trade_spreads: np.ndarray = field(default_factory=lambda: np.empty(0))
    trade_bid_sizes: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    trade_ask_sizes: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    # How many units of the shock found nothing left to trade against (0 if there was no shock).
    shock_unfilled: int = 0
    # Value traders (filled only if run_simulation had n_value_traders above 0): the asset's true value
    # in each step, and each trader's own fixed error (shift) in estimating it.
    true_value_series: np.ndarray = field(default_factory=lambda: np.empty(0))
    # News (filled only if run_simulation had news_chance above 0): the steps at the end of which the
    # true value jumped, and each jump in ticks (+ up, - down).
    news_steps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    news_jumps: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Poisson trader (filled only if run_simulation had poisson_chance above 0): the steps at the end of
    # which it placed an order, each order's size in units (+ buy, - sell), and how many units of each
    # found nothing left to trade against.
    poisson_steps: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    poisson_sizes: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    poisson_unfilled: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    # Order splitting (filled only if run_simulation was given splitting): the size of every hidden
    # order started, in order (D42).
    hidden_order_sizes: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    # Placement from the best price (filled only if run_simulation was given placement): how many
    # provider orders were placed, how many distances were drawn again, and how many orders crossed
    # the spread and traded at once (D45).
    placement_counts: Dict[str, int] = field(default_factory=dict)
    # Queue dynamics (filled only if run_simulation was given a queue_tape): the sums of the quote
    # tape's meters, one per group of events (D50; see analysis/queue_dynamics.py).
    queue_dynamics: Dict[int, dict] = field(default_factory=dict)
    # Momentum traders (filled only if run_simulation had n_momentum_traders above 0): for each order of
    # trader present, the price move it predicted in each step (0 until the window has filled).
    trend_series: Dict[int, np.ndarray] = field(default_factory=dict)
    value_shifts: np.ndarray = field(default_factory=lambda: np.empty(0))


def check_stability_condition(alpha: float, mu: float, delta: float) -> None:
    """
    Paper's Eq. 1-3: the book only stays populated in equilibrium if
    alpha* = alpha * (1 - delta) > mu. If this doesn't hold, the book
    empties out over time regardless of what the agents do. That is a
    parameter problem, not a finding, so the run is refused here rather
    than left to fail later.
    """
    alpha_star = alpha * (1 - delta)
    if not (alpha_star > mu):
        raise ValueError(
            f"Stability condition alpha*(1-delta) > mu is violated: "
            f"alpha*={alpha_star:.4f}, mu={mu}. The book will empty out. "
            f"See Preis et al. Eq. 1-3."
        )
    if not (delta > 0):
        raise ValueError("delta must be > 0 for a stable order book (Eq. 3).")


def _check_mix(mix: Optional[Mapping[AgentType, int]], n_agents: int, name: str) -> Dict[AgentType, int]:
    """The mix to use: {agent type: number of agents}. None means the paper's population, every
    agent acting every step with unit orders."""
    if mix is None:
        return {AgentType(): n_agents}
    if any(count < 0 for count in mix.values()):
        raise ValueError(f"{name}: the number of agents of a type cannot be negative")
    if sum(mix.values()) != n_agents:
        raise ValueError(f"{name}: the numbers of agents must add up to n_agents = {n_agents}, "
                         f"got {sum(mix.values())}")
    return {agent_type: count for agent_type, count in mix.items() if count > 0}


def run_simulation(
    n_agents: int,
    alpha: float,
    mu: float,
    delta: float,
    lambda_: float,
    q_provider: float = 0.5,
    q_taker: float = 0.5,
    n_steps: int = 100_000,
    pre_opening_steps: int = 10,
    p0: int = 1_000_000,
    seed: Optional[int] = None,
    depth_record_from: Optional[int] = None,
    depth_record_every: int = 1,
    method: str = "fast",
    keep_trades: bool = True,
    record_trade_prices: bool = False,
    trade_summary_block: int = 1,
    taker_flow: Optional[SideProbability] = None,
    depth_coupling: float = 0.0,
    q_rms: Optional[float] = None,
    volatility: Optional[VolatilitySettings] = None,
    shock: Optional[Shock] = None,
    record_sides: bool = False,
    record_trades: bool = False,
    provider_mix: Optional[Mapping[AgentType, int]] = None,
    taker_mix: Optional[Mapping[AgentType, int]] = None,
    n_value_traders: int = 0,
    true_value_step: float = 1.0,
    value_spread: float = 50.0,
    news_chance: float = 0.0,
    news_jump: float = 30.0,
    news_jump_spread: float = 10.0,
    poisson_chance: float = 0.0,
    poisson_rate: float = 0.03,
    n_momentum_traders: int = 0,
    momentum_orders: Sequence[int] = (2,),
    momentum_window: int = 50,
    momentum_scale: float = 1.0,
    splitting: Optional[SplittingSettings] = None,
    placement: Optional[PlacementSettings] = None,
    queue_tape: Optional[QuoteTape] = None,
) -> SimulationResult:
    """
    Run the base Preis et al. model for n_steps, after a pre-opening
    sequence of provider-only steps to give the book initial depth.

    n_agents is used for both providers and takers, matching the paper's
    N_A convention (same agent count for both populations).

    If depth_record_from is given, the book's depth profile relative to the
    midpoint is recorded at the end of every depth_record_every-th step from
    that step index (0 = first step after pre-opening) to the end of the run (every 1 step by default).

    method selects how each step's random events are generated. Both give the
    same distribution of outcomes; they differ only in cost and random stream
    (the same seed gives different, but statistically equivalent, runs):
      "agents": the literal reference. Every agent flips its own alpha / mu coin
                and every resting order is tested for cancellation, one by one.
      "fast":   draws how many providers act, orders are cancelled and takers
                act from a Binomial, then picks that many agents / orders at
                random. Valid because agents are IID and each order is
                cancelled independently with probability delta. Several times
                faster; use for long runs.

    record_trade_prices=True stores the first / last / median / mean trade price
    of every step (result.trade_price_steps) in a compact form. With trade_summary_block above 1 (the
    event summariser's block, D47) each entry covers that many steps instead of one.
    keep_trades=False stops the book keeping a Trade object per trade, which
    saves a lot of memory in long runs (result.book.trades is then empty;
    result.n_trades still counts the trades).

    taker_flow (see buy_probability.py) makes the takers' buy probability a shared, time-varying value
    (asymmetric order flow, paper Fig. 3) instead of the fixed q_taker, which is then ignored. Each
    step's takers use taker_flow.q; it then advances, so the first step uses its starting value
    (1/2). The values used are returned in result.q_taker_series. Pass a fresh flow object per run. 
    (Don't use the same one between simulations, as will start in different places)

    depth_coupling (C_lambda in the paper's Eq. 4) makes the providers' mean entry depth change with the
    order-flow imbalance: lambda(t) = lambda_ * (1 + |q(t) - 1/2| / q_rms * depth_coupling), where q(t)
    is the takers' buy probability in that step and q_rms is sqrt(<(q - 1/2)^2>). 0 (the default) keeps
    the depth fixed at lambda_. It needs a taker_flow and q_rms. Providers and takers in a step use the
    same q(t). The values used are returned in result.lambda_series.

    volatility (see abm/agents/volatility_provider.py; docs/volatility_provider/decisions.md, D39) makes every
    provider a VolatilityProvider: their mean entry depth follows the recent volatility of the mid-price,
    compared with its long-run average, instead of Eq. 4. The depth is worked out once per step from the
    mid-prices up to the end of the step before, and returned in result.lambda_series. None (the default)
    leaves the run exactly as it was. It cannot be combined with depth_coupling.

    shock injects one large market order (see Shock) at the end of the given step. None (the default)
    leaves the run exactly as it was without this option.

    record_sides=True stores the best bid, the best ask, the resting units at each of them, and the
    number of resting orders and of resting units on each side at the end of every step
    (result.best_bid_series etc.). Orders and units are the same number while every order is one unit.
    It uses no random numbers, so it does not change the run.

    record_trades=True stores the step and price of every trade after the pre-opening, in order
    (result.trade_steps, result.trade_prices), and the mid-price just before each (result.trade_mids),
    for statistics in trade time. With them come each trade's size, side and order id, and the spread
    and units at the best prices just before it (result.trade_sizes etc., D49). It does not change the run.

    provider_mix and taker_mix give agents different speeds and order sizes (see AgentType). Each is
    {agent type: number of agents} and must add up to n_agents, e.g.
        {AgentType(1, 1): 100, AgentType(2, 2): 100, AgentType(4, 4): 50}.
    None (the default) is the paper's population. Agents of a slower type are spread evenly over the
    steps: the i-th agent of a type has offset i % interval, so about the same number get their
    chance on every step. On its step an agent still acts with probability alpha (or mu), as before.

    n_value_traders turns that many of the n_agents takers into value traders (see ValueTrader in
    abm/agents/value_trader.py); 0 (the default) leaves the run exactly as it was. They act at the same rate mu, so the
    number of orders per step is unchanged. They all estimate the asset's true value, which does not
    depend on the price: it starts at the midpoint at the end of the pre-opening, then moves like a
    random walk, by a normally distributed step with standard deviation true_value_step ticks each
    step (short-term uncertainty about the value; 0 means none). Each trader's own value is the true value plus a fixed error, + or -
    with equal chance and exponentially distributed with mean value_spread ticks. If taker_mix is given
    with value traders, it must add up to the takers that are left, n_agents - n_value_traders. The
    true value in each step is returned in result.true_value_series.

    news_chance (needs value traders) is the chance, each step, that news makes the true value jump
    (docs/decisions.md, D32); 0 (the default) leaves the run exactly as it was. The chance is the same
    every step, whatever happened before, so news comes once per 1 / news_chance steps on average at
    random times. A jump is up or down with equal chance, and its size is normally distributed with
    mean news_jump and standard deviation news_jump_spread ticks (its absolute value is taken). It
    happens after the takers, like the small step, so value traders act on it from the next step.
    News has its own random numbers, so a run with news is the same as without it up to the first
    jump. The steps and the jumps are returned in result.news_steps and result.news_jumps.

    poisson_chance adds the Poisson trader (docs/decisions.md, D34): an outside trader that, with this
    chance each step, places one market order at the end of the step, like a shock. 0 (the default)
    leaves the run exactly as it was. Its size is poisson_rate units per step since its last order
    (since step 0 for the first), rounded, at least 1, and it buys or sells with equal chance. It has
    its own random numbers, so a run is the same as without it up to its first order. The orders are
    returned in result.poisson_steps, result.poisson_sizes (+ buy, - sell) and result.poisson_unfilled.

    n_momentum_traders turns that many of the remaining takers into momentum traders (see
    MomentumTrader in abm/agents/momentum_trader.py); 0 (the default) leaves the run exactly as it was. They act at the same
    rate mu. They read the trend from the mid-prices at the end of the last momentum_window steps, and
    momentum_orders says how many derivatives they see (1, 2 or 3); with several orders listed they are
    split equally between them (an order listed twice gets twice the share, e.g. (1, 1, 2) is two
    thirds order 1 and one third order 2). A trader buys with probability 1/2 + 1/2 tanh(predicted move /
    (momentum_scale x typical size)), where the predicted move (in ticks) is the fitted trend carried
    momentum_window steps forward, and the typical size is that of its order's predictions so far
    (see TypicalSize in abm/agents/momentum_trader.py). momentum_scale = 1 means a signal of one typical size makes a
    trader fairly sure (a 0.88 chance of following it); a larger value makes them more cautious. Until
    the window has filled, and for the first momentum_window steps after, they have no trend to follow
    (or no idea yet of its normal size) and buy or sell with equal chance. If taker_mix is given, it must add up to the takers left after value and momentum traders.
    The predicted moves are returned in result.trend_series.

    splitting turns a share of the takers into splitters (docs/takers/decisions.md, D42; see
    abm/agents/order_splitting.py); None (the default) leaves the run exactly as it was. A splitter acts like
    a taker, with chance mu per step, but places one unit of one of splitting.n_hidden hidden orders,
    picked at random, on that order's side; hidden order sizes follow a power law with exponent
    splitting.alpha, and their sides are buys or sells with equal chance. The other takers are
    unchanged (with taker_flow, their side follows q(t)). The hidden orders have their own random
    numbers. The size of every hidden order started is returned in result.hidden_order_sizes. It needs
    the paper's unit takers (no taker_mix).

    placement replaces how providers choose the price of a limit order (docs/providers/decisions.md,
    D45; see abm/agents/placement.py); None (the default) keeps the paper's exponential distance from the
    mid-price. With it, the distance is measured from the best price on the order's own side and drawn
    from placement.rule ("bmp" or "student"); lambda_ is then not used for placement. Orders that would
    cross the spread are drawn again (placement.crossing = "redraw") or trade at once ("allow"). The
    counts of orders placed, drawn again and crossed are returned in result.placement_counts. It needs
    the paper's unit providers (no provider_mix) and cannot be combined with Eq. 4 or volatility.

    queue_tape (a QuoteTape, abm/measurement_agents.py; docs/queue_dynamics/decisions.md, D50) writes
    the run's trade and best-quote rows, event by event, and measures the queues at the best prices from
    them as for the E-mini. Its sums are returned in result.queue_dynamics. It uses no random numbers,
    so the run is unchanged. Pass a fresh one per run.
    """
    if method not in ("fast", "agents"):
        raise ValueError(f"method must be 'fast' or 'agents', got {method!r}")
    if depth_coupling < 0:
        raise ValueError("depth_coupling must be 0 or more")
    if depth_coupling > 0 and taker_flow is None:
        raise ValueError("depth_coupling needs a taker_flow: lambda(t) depends on the takers' q(t)")
    if depth_coupling > 0 and not (q_rms and q_rms > 0):
        raise ValueError("depth_coupling needs q_rms > 0, the value of sqrt(<(q - 1/2)^2>) in Eq. 4")
    if volatility is not None and depth_coupling > 0:
        raise ValueError("volatility providers replace Eq. 4: use either volatility or depth_coupling, not both")
    if shock is not None and not (0 <= shock.step < n_steps):
        raise ValueError(f"shock.step must be a recorded step, 0 to {n_steps - 1}")
    if shock is not None and shock.size < 1:
        raise ValueError("shock.size must be at least 1")
    if not (0 <= n_value_traders <= n_agents):
        raise ValueError(f"n_value_traders must be between 0 and n_agents = {n_agents}")
    if true_value_step < 0:
        raise ValueError("true_value_step must be 0 or more")
    if not (0 <= news_chance <= 1):
        raise ValueError("news_chance must be between 0 and 1")
    if news_chance > 0 and n_value_traders == 0:
        raise ValueError("news_chance needs value traders: news moves the true value, which only they see")
    if news_jump < 0 or news_jump_spread < 0:
        raise ValueError("news_jump and news_jump_spread must be 0 or more")
    if not (0 <= poisson_chance <= 1):
        raise ValueError("poisson_chance must be between 0 and 1")
    if poisson_rate <= 0:
        raise ValueError("poisson_rate must be above 0")
    if n_momentum_traders < 0 or n_value_traders + n_momentum_traders > n_agents:
        raise ValueError(f"value and momentum traders together must be between 0 and n_agents = {n_agents}")
    if n_momentum_traders and (not momentum_orders or any(o not in (1, 2, 3) for o in momentum_orders)):
        raise ValueError("momentum_orders must list orders of 1, 2 or 3")
    if momentum_scale <= 0:
        raise ValueError("momentum_scale must be above 0")
    if value_spread < 0:
        raise ValueError("value_spread must be 0 or more")
    if splitting is not None and taker_mix is not None:
        raise ValueError("splitting needs the paper's unit takers: leave taker_mix out")
    if placement is not None and (provider_mix is not None or depth_coupling > 0 or volatility is not None):
        raise ValueError("placement needs the paper's unit providers, without Eq. 4 or volatility")
    provider_mix = _check_mix(provider_mix, n_agents, "provider_mix")
    taker_mix = _check_mix(taker_mix, n_agents - n_value_traders - n_momentum_traders, "taker_mix")
    fast = method == "fast"
    check_stability_condition(alpha, mu, delta)

    rng = random.Random(seed)
    # News draws from its own stream, so the main one is the same with or without news.
    news_rng = random.Random(None if seed is None else f"news-{seed}")
    poisson_rng = random.Random(None if seed is None else f"poisson-{seed}")    # the same for the Poisson trader
    split_rng = random.Random(None if seed is None else f"split-{seed}")        # and for the hidden orders

    # --- Measurement agents (D47). The event recorder listens to the book's trades as they happen; the
    # others observe at the end of each step. None of them uses random numbers.
    recorder = EventRecorder(keep_log=record_trades) if (record_trade_prices or record_trades) else None
    trade_listeners = [a.on_trade for a in (recorder, queue_tape) if a is not None]
    if len(trade_listeners) > 1:
        def on_trade(trade):
            for listener in trade_listeners:
                listener(trade)
    else:
        on_trade = trade_listeners[0] if trade_listeners else None
    book = OrderBook(keep_trades=keep_trades, on_trade=on_trade,
                     on_event=queue_tape.on_event if queue_tape is not None else None)
    if recorder is not None:
        recorder.book = book
    if queue_tape is not None:
        queue_tape.book = book
    queue_agent = QueueAgent(n_steps, record_sides=record_sides, snapshot_from=depth_record_from,
                             snapshot_every=depth_record_every)
    mid_agent = MidPriceAgent()
    summariser = EventSummariser(recorder, n_steps, block=trade_summary_block) if record_trade_prices else None
    volatility_agent = VolatilityAgent(volatility, mid_agent) if volatility is not None else None

    # --- Trading agents. They are created type by type. Within a type, agent i gets offset i % interval,
    # which spreads that type evenly over the steps. With the default mix this is the paper's population.
    provider_ids, taker_ids = itertools.count(0), itertools.count(n_agents)     # agent ids, as before
    provider_class = VolatilityProvider if volatility is not None else LiquidityProvider
    providers = [
        provider_class(agent_id=next(provider_ids), alpha=alpha, q_provider=q_provider, lambda_=lambda_,
                       interval=agent_type.interval, size=agent_type.size, offset=i % agent_type.interval)
        for agent_type, count in provider_mix.items() for i in range(count)
    ]
    # Placement from the best price (D45): every provider uses the same distribution and shares one
    # set of counts. They keep their ids, rates and turns.
    placement_counts = PlacementCounts() if placement is not None else None
    if placement is not None:
        sampler = DistanceSampler(placement)
        providers = [PlacingProvider(agent_id=p.agent_id, alpha=alpha, q_provider=q_provider, lambda_=lambda_,
                                     interval=p.interval, size=1, offset=p.offset, sampler=sampler,
                                     counts=placement_counts) for p in providers]
    takers = [
        LiquidityTaker(agent_id=next(taker_ids), mu=mu, q_taker=q_taker,
                       interval=agent_type.interval, size=agent_type.size, offset=i % agent_type.interval)
        for agent_type, count in taker_mix.items() for i in range(count)
    ]
    # Splitters take the place of the first share of the takers (all of type 1 unit, every step), so a
    # share of the market orders comes from the hidden orders. The takers that act in a step are picked
    # in a random order, so the splitters' pieces are mixed in with the random takers' orders.
    hidden = HiddenOrders(splitting, split_rng) if splitting is not None else None
    if hidden is not None:
        for i in range(round(splitting.share * len(takers))):
            t0 = takers[i]
            takers[i] = SplittingTaker(agent_id=t0.agent_id, mu=mu, q_taker=q_taker, interval=t0.interval,
                                       size=1, offset=t0.offset, hidden=hidden)
    # Value traders take the place of some of the takers. Each draws its own shift once, here.
    value_traders = [
        ValueTrader(agent_id=next(taker_ids), mu=mu, shift=draw_value_shift(rng, value_spread))
        for _ in range(n_value_traders)
    ]
    # Momentum traders also take the place of takers, split equally between the entries listed. An
    # order listed twice gets twice the share: (1, 1, 2) is two thirds order 1 and one third order 2.
    listed = list(momentum_orders) if n_momentum_traders else []
    momentum_traders = [
        MomentumTrader(agent_id=next(taker_ids), mu=mu, order=listed[i * len(listed) // n_momentum_traders])
        for i in range(n_momentum_traders)
    ]
    orders = list(dict.fromkeys(listed))                   # each order once, for reading the trends
    trend_agent = TrendAgent(momentum_window, orders, n_steps, mid_agent) if momentum_traders else None

    # The measurement agents in the order they observe at the end of a step (D47).
    measurers = [a for a in (recorder, queue_agent, mid_agent, volatility_agent, trend_agent, summariser)
                 if a is not None]

    # --- Who acts in each part of a step (abm/turns.py). Takers, value traders and momentum traders act
    # in one random order, so no group always goes first.
    mixed = bool(value_traders or momentum_traders)
    provider_phase = Phase([providers], fast, rng)
    taker_phase = Phase([takers, value_traders, momentum_traders], fast, rng, shuffle_fast=mixed,
                        shuffle_per_agent=mixed or hidden is not None)

    # --- Step processes (abm/step_processes.py), in the order they are called (see there).
    true_value = TrueValue(p0, true_value_step, rng, n_steps) if value_traders else None
    news = News(true_value, news_chance, news_jump, news_jump_spread, news_rng) if news_chance > 0 else None
    flow = TakerFlow(taker_flow, rng, n_steps) if taker_flow is not None else None
    depth_rule: Optional[StepProcess] = None
    if depth_coupling > 0:
        depth_rule = Eq4Depth(lambda_, q_rms, depth_coupling, n_steps)
    elif volatility is not None:
        depth_rule = VolatilityDepth(volatility, lambda_, volatility_agent, n_steps)
    momentum = (MomentumChances(trend_agent, MomentumBuyChances(orders, momentum_window, momentum_scale))
                if momentum_traders else None)
    shock_order = ShockOrder(shock.step, shock.size, shock.side) if shock is not None else None
    poisson = PoissonTrader(poisson_chance, poisson_rate, poisson_rng) if poisson_chance > 0 else None
    processes = [p for p in (true_value, news, flow, depth_rule, momentum, shock_order, poisson) if p is not None]

    def trading_agents_act(phase: Phase, t: int, conditions: Conditions) -> int:
        """Every agent of the phase that acts in step t acts. Returns the number of market orders that
        were not filled completely (the book side they needed was empty, or ran out part-way through a
        bigger order); under normal conditions it stays 0. Limit orders are never counted."""
        failures = 0
        for agent in phase.acting(t):
            outcome = agent.act(book, t, conditions, rng)
            if outcome is not None and outcome is not OrderResult.EXECUTED:
                failures += 1
        return failures

    def cancellation_sweep() -> None:
        """Each resting order is cancelled with probability delta."""
        if fast:
            # How many orders are cancelled is drawn from a Binomial, then that many are picked at random.
            k = rng.binomialvariate(book.total_orders(), delta)
            for order_id in book.sample_resting_order_ids(k, rng):
                book.cancel_order(order_id)
        else:
            # Ids are listed first, so the book is not changed while it is being read.
            for side in (Side.BID, Side.ASK):
                for order_id in book.resting_order_ids(side):
                    if rng.random() < delta:
                        book.cancel_order(order_id)

    # --- Pre-opening: providers only, so takers never face an empty book. The processes and the
    # measurement agents start at step 0 (the event recorder ignores pre-opening trades).
    for t in range(pre_opening_steps):
        trading_agents_act(provider_phase, t, Conditions(start_price=p0))

    n_match_failures = 0
    for t in range(pre_opening_steps, pre_opening_steps + n_steps):
        step = t - pre_opening_steps
        if recorder is not None:
            recorder.begin_step(step)
        if queue_tape is not None:
            queue_tape.begin_step(step)
        conditions = Conditions(start_price=p0)
        for process in processes:               # 0. What the trading agents are told this step
            process.start_of_step(conditions, book, step)
        trading_agents_act(provider_phase, t, conditions)                       # 1. Providers act
        cancellation_sweep()                                                    # 2. Cancellations
        n_match_failures += trading_agents_act(taker_phase, t, conditions)     # 3. Takers (and value/momentum traders) act
        for process in processes:               # 4. True value, news, q(t), shock, Poisson trader
            process.after_trading(book, t, step)
        for agent in measurers:                 # 5. The measurement agents observe (D47)
            agent.observe(book, step)

    return SimulationResult(
        mid_price_series=mid_agent.series,
        total_orders_series=queue_agent.total_orders_series,
        n_match_failures=n_match_failures,
        n_trades=book.n_trades,
        book=book,
        depth_profile_sum=queue_agent.depth_sum,
        n_depth_snapshots=queue_agent.n_snapshots,
        trade_price_steps=summariser.summaries if summariser is not None else {},
        q_taker_series=flow.series if flow is not None else np.empty(0),
        lambda_series=depth_rule.series if depth_rule is not None else np.empty(0),
        best_bid_series=queue_agent.best_bid_series,
        best_ask_series=queue_agent.best_ask_series,
        n_bids_series=queue_agent.n_bids_series,
        n_asks_series=queue_agent.n_asks_series,
        bid_volume_series=queue_agent.bid_volume_series,
        ask_volume_series=queue_agent.ask_volume_series,
        best_bid_size_series=queue_agent.best_bid_size_series,
        best_ask_size_series=queue_agent.best_ask_size_series,
        trade_steps=np.array(recorder.trade_steps if recorder is not None else [], dtype=int),
        trade_prices=np.array(recorder.trade_prices if recorder is not None else [], dtype=int),
        trade_mids=np.array(recorder.trade_mids if recorder is not None else [], dtype=float),
        trade_sizes=np.array(recorder.trade_sizes if recorder is not None else [], dtype=int),
        trade_sides=np.array(recorder.trade_sides if recorder is not None else [], dtype=int),
        trade_orders=np.array(recorder.trade_orders if recorder is not None else [], dtype=np.int64),
        trade_spreads=np.array(recorder.trade_spreads if recorder is not None else [], dtype=float),
        trade_bid_sizes=np.array(recorder.trade_bid_sizes if recorder is not None else [], dtype=int),
        trade_ask_sizes=np.array(recorder.trade_ask_sizes if recorder is not None else [], dtype=int),
        shock_unfilled=shock_order.unfilled if shock_order is not None else 0,
        true_value_series=true_value.series if true_value is not None else np.empty(0),
        news_steps=np.array(news.steps if news is not None else [], dtype=int),
        news_jumps=np.array(news.jumps if news is not None else [], dtype=float),
        poisson_steps=np.array(poisson.steps if poisson is not None else [], dtype=int),
        poisson_sizes=np.array(poisson.sizes if poisson is not None else [], dtype=int),
        poisson_unfilled=np.array(poisson.unfilled if poisson is not None else [], dtype=int),
        hidden_order_sizes=np.array(hidden.sizes if hidden is not None else [], dtype=np.int64),
        placement_counts=vars(placement_counts).copy() if placement_counts is not None else {},
        queue_dynamics=queue_tape.summaries() if queue_tape is not None else {},
        value_shifts=np.array([v.shift for v in value_traders]),
        trend_series=trend_agent.series_in_force() if trend_agent is not None else {},
    )


if __name__ == "__main__":
    # Paper's representative parameter set (Fig. 2 caption):
    # alpha=0.15, mu=0.025, delta=0.025, lambda_0=100, N_A=250, q=0.5
    result = run_simulation(
        n_agents=250,
        alpha=0.15,
        mu=0.025,
        delta=0.025,
        lambda_=100,
        q_provider=0.5,
        q_taker=0.5,
        n_steps=10_000,   # scaled down from the paper's 1e6 for a quick check
        seed=42,
    )
    prices = [p for p in result.mid_price_series if p is not None]
    print(f"steps recorded: {len(result.mid_price_series)}")
    print(f"trades executed: {result.n_trades}")
    print(f"taker match failures (empty book on target side): {result.n_match_failures}")
    print(f"final total orders in book: {result.total_orders_series[-1]}")
    print(f"mid price: start={prices[0]:.1f}, end={prices[-1]:.1f}, "
          f"min={min(prices):.1f}, max={max(prices):.1f}")
