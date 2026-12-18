"""
What every trading agent has in common (D48): when it gets a chance to act, the coin it flips on that
chance, and one way for the simulation to make it act. Also the Conditions that the simulation passes
to every agent at each step.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, Optional

from abm.orderbook import OrderBook, OrderResult


def is_turn(timestamp: int, interval: int, offset: int) -> bool:
    """True on the steps where an agent with this interval and offset gets its chance to act:
    every interval-th step. The offset (0 to interval - 1) shifts which steps those are, so that
    slow agents can be spread over the steps instead of all acting together."""
    return (timestamp + offset) % interval == 0


@dataclass
class Conditions:
    """Everything the simulation tells the trading agents at one step, apart from the book itself
    (which they read directly when they act). It is filled at the start of the step by the step
    processes (abm/step_processes.py) and stays the same for the whole step. Each agent reads only
    the parts it needs; a part that no process sets stays None (or empty).

    start_price          p0: the price used before the book has a mid-price (the providers' fallback)
    q                    the shared buy probability q(t) of the takers (asymmetric order flow); None
                         means each taker uses its own fixed q_taker
    lambda_              the providers' mean entry depth lambda(t) (Eq. 4 or the volatility providers);
                         None means each provider uses its own fixed lambda_
    true_value           the asset's true value, seen by the value traders
    momentum_buy_chance  each momentum order's chance of buying in this step
    """
    start_price: int
    q: Optional[float] = None
    lambda_: Optional[float] = None
    true_value: Optional[float] = None
    momentum_buy_chance: Dict[int, float] = field(default_factory=dict)


@dataclass(kw_only=True)
class TradingAgent:
    """The part shared by every trading agent: its speed and order size (see AgentType in preis.py)
    and its turn. Each kind of agent adds its own settings, its `rate` (the chance of acting on its
    turn: alpha for providers, mu for the others) and two methods:

        submit(...)                               its order, from inputs named for that kind of agent
        act(book, timestamp, conditions, rng)     the same, with the inputs read from the Conditions

    The simulation only calls takes_turn and act, so it treats every kind of agent the same way.
    act returns the result of a market order, or None if the agent placed a limit order (or nothing),
    so the simulation can count market orders that were not filled completely.
    """
    interval: int = 1  # gets a chance to act every interval-th step (see AgentType)
    size: int = 1      # units per order
    offset: int = 0    # which of those steps: acts when (timestamp + offset) is a multiple of interval

    @property
    def rate(self) -> float:
        raise NotImplementedError

    def takes_turn(self, timestamp: int, rng: random.Random) -> bool:
        """The per-agent method's coin flip: True if this agent acts at this step. On a step that is
        not its turn it returns False without using a random number; on its turn it acts with
        probability `rate`. (The fast method chooses the acting agents in one go instead, see
        abm/turns.py.)"""
        return is_turn(timestamp, self.interval, self.offset) and rng.random() < self.rate

    def act(self, book: OrderBook, timestamp: int, conditions: Conditions,
            rng: random.Random) -> Optional[OrderResult]:
        raise NotImplementedError
