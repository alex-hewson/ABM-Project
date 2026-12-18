"""
Value traders (docs/decisions.md, D28; the true value they estimate, D30): the first agents that react
to the market. Each buys when the price is below its own idea of the value and sells when it is above.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

from abm.agents.base import Conditions, TradingAgent
from abm.orderbook import OrderBook, OrderResult, Side


def draw_value_shift(rng: random.Random, spread: float) -> float:
    """A trader's own error in estimating the true value, in ticks: plus or minus with equal
    chance, with a size drawn from an exponential distribution with mean `spread`. So most traders
    sit close to the true value and a few sit far away. spread = 0 gives every trader a shift of 0."""
    if spread == 0:
        return 0.0
    size = rng.expovariate(1.0 / spread)
    return size if rng.random() < 0.5 else -size


def market_price(book: OrderBook, reference: float) -> float:
    """The price a value trader compares its value with: the midpoint. If one side of the book is
    empty there is no midpoint, so the best price that does exist is used, or the reference if the
    book is completely empty."""
    best_bid, best_ask = book.best_bid(), book.best_ask()
    if best_bid is not None and best_ask is not None:
        return (best_bid + best_ask) / 2.0
    if best_ask is not None:
        return float(best_ask)
    if best_bid is not None:
        return float(best_bid)
    return reference


@dataclass
class ValueTrader(TradingAgent):
    '''
    It has its own idea of what the asset is worth: the asset's true value, which every value trader
    estimates (the simulation passes it in as `reference`), plus the trader's own fixed error, its shift.
    The shift is what makes the traders disagree: some put the value a little above the true value, some a
    little below, a few far from it. The true value does not depend on the price; it only moves with news
    (see run_simulation), so a trader does not change its mind just because the price has moved.

    When its turn comes it compares its value with the current price:
        price below its value  -> the asset looks cheap, so it buys
        price above its value  -> the asset looks dear, so it sells
    It does this with a limit order AT its value, so it never pays more than it thinks the asset is worth
    (or sells for less). If that price crosses the spread the order trades at once, like a market order;
    if not, it rests in the book at the trader's value.

    When the price is at the true value, about half of the traders want to buy and half want to sell, so
    their orders balance. After a fall, traders whose value sat just below the old price now find the price
    below their value and switch from selling to buying. That is what pulls the price back.
    '''
    agent_id: int
    mu: float          # probability of submitting an order on its step (the same rate as a taker)
    shift: float       # its value is the true value (`reference`) plus this many ticks (+ or -)
    # interval, size and offset: see TradingAgent (base.py)

    @property
    def rate(self) -> float:
        return self.mu

    def maybe_submit(self, book: OrderBook, timestamp: int, reference: float,
                     rng: random.Random) -> Optional[int]:
        """On its turn, with probability mu, submit (below). None if it did not act."""
        return self.submit(book, timestamp, reference) if self.takes_turn(timestamp, rng) else None

    def submit(self, book: OrderBook, timestamp: int, reference: float) -> Optional[int]:
        '''
        Compare this trader's value with the current price and place a limit order at the value.
        Returns the order_id, or None if the price is exactly at its value (nothing to do).

        The limit price is rounded to a whole tick on the safe side: down for a buy, up for a sell,
        so the trader never trades at a price worse than its value. No random numbers are used.
        '''
        value = reference + self.shift
        price = market_price(book, reference)
        if value > price:
            return book.submit_limit_order(Side.BID, math.floor(value), timestamp,
                                           agent_id=self.agent_id, quantity=self.size)
        if value < price:
            return book.submit_limit_order(Side.ASK, math.ceil(value), timestamp,
                                           agent_id=self.agent_id, quantity=self.size)
        return None

    def act(self, book: OrderBook, timestamp: int, conditions: Conditions,
            rng: random.Random) -> Optional[OrderResult]:
        """submit, with the true value from the conditions. A limit order, so None."""
        self.submit(book, timestamp, conditions.true_value)
        return None
