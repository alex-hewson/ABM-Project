"""
Momentum traders (docs/decisions.md, D31): agents that follow the trend. Each buys when the price has
been rising and sells when it has been falling, so it makes any trend that forms stronger.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Iterable, Optional

from abm.agents.base import Conditions, TradingAgent
from abm.orderbook import OrderBook, Side, OrderResult


class TypicalSize:
    """The typical size of a signal so far: the square root of the average of its squares, with
    the first `memory` values counting equally and each newer value then counting 1/memory (an
    exponentially weighted average). It forgets slowly, so a sudden strong signal still stands out."""

    def __init__(self, memory: int = 1000):
        self.memory = memory
        self.count = 0
        self.mean_square = 0.0

    def add(self, value: float) -> None:
        self.count += 1
        weight = max(1.0 / self.count, 1.0 / self.memory)
        self.mean_square += weight * (value * value - self.mean_square)

    @property
    def value(self) -> float:
        return self.mean_square ** 0.5


def momentum_buy_probability(predicted_move: float, scale: float) -> float:
    """1/2 + 1/2 * tanh(predicted_move / scale): the chance that a momentum trader buys."""
    return 0.5 + 0.5 * math.tanh(predicted_move / scale)


class MomentumBuyChances:
    """Each momentum order's chance of buying in a step: the traders' decision rule (D31), worked out
    once per step for all the traders of an order, since they all see the same trend.

    The trend agent publishes each order's predicted move at the end of a step. At the start of the
    next step that move is compared with the typical size of that order's earlier predictions:
        chance of buying = 1/2 + 1/2 tanh(predicted move / (scale x typical size))
    and then added to the typical size. Until the trend agent's window has filled, and for the first
    `window` predictions after that, there is no trend (or no idea yet of its normal size), and the
    chance is 1/2."""

    def __init__(self, orders: Iterable[int], window: int, scale: float):
        self.window = window
        self.scale = scale
        self.typical: Dict[int, TypicalSize] = {order: TypicalSize() for order in orders}

    def update(self, moves: Dict[int, float], full: bool) -> Dict[int, float]:
        """This step's chances, from the moves the trend agent published (full: its window has filled)."""
        chances: Dict[int, float] = {}
        for order, size in self.typical.items():
            move = moves[order]
            # Compared with the typical size of the earlier predictions, then added to it.
            warmed_up = size.count >= self.window and size.value > 0
            chances[order] = momentum_buy_probability(move, self.scale * size.value) if warmed_up else 0.5
            if full:
                size.add(move)
        return chances


@dataclass
class MomentumTrader(TradingAgent):
    '''
    It only looks at the last few mid-prices (the window, 10 steps by default). A curve is fitted through
    them, and the trader uses the curve's derivatives at the latest step to guess where the price is
    heading. Traders differ in how many derivatives they can see, their order:
        order 1   the slope only (is the price going up or down?)
        order 2   also the curvature (is the move speeding up or slowing down?)
        order 3   also the third derivative (is that speeding up changing?)
    The guess is the fitted curve carried forward `horizon` steps (by default as many as the window):
        predicted move = v*h + a*h^2/2 + j*h^3/6
    with v, a and j the first, second and third derivatives the trader can see.

    It then buys with probability 1/2 + 1/2 * tanh(predicted move / scale): about 50/50 when there is no
    trend, almost always a buy when the price is clearly heading up, almost always a sell when it is
    heading down. The predicted move is published by the trend agent (abm/measurement_agents.py, D47).
    The scale is the typical size of that trader's own predictions (TypicalSize and MomentumBuyChances above), so
    each trader reacts to how unusual its signal is, not to its raw size: the higher derivatives are much
    noisier, and without this the order-2 and order-3 traders would almost always be all-in on noise
    (docs/decisions.md, D31). It uses market orders, because a trend follower wants to trade now, not wait.
    '''
    agent_id: int
    mu: float          # probability of submitting an order on its step (the same rate as a taker)
    order: int         # how many derivatives of the price it can see: 1, 2 or 3
    # interval, size and offset: see TradingAgent (base.py)

    @property
    def rate(self) -> float:
        return self.mu

    def maybe_submit(self, book: OrderBook, timestamp: int, buy_probability: float,
                     rng: random.Random) -> Optional[OrderResult]:
        """On its turn, with probability mu, submit (below). None if it did not act."""
        return self.submit(book, timestamp, buy_probability, rng) if self.takes_turn(timestamp, rng) else None

    def submit(self, book: OrderBook, timestamp: int, buy_probability: float,
               rng: random.Random) -> OrderResult:
        """A market order: a buy with probability buy_probability (worked out from the trend this
        trader can see, see MomentumBuyChances), otherwise a sell."""
        side = Side.BID if rng.random() < buy_probability else Side.ASK
        result, _ = book.submit_market_order(side, timestamp, agent_id=self.agent_id, quantity=self.size)
        return result

    def act(self, book: OrderBook, timestamp: int, conditions: Conditions,
            rng: random.Random) -> Optional[OrderResult]:
        """submit, with this step's buy chance for this trader's order from the conditions."""
        return self.submit(book, timestamp, conditions.momentum_buy_chance[self.order], rng)
