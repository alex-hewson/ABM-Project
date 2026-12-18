"""
The paper's two agents (Preis et al. 2006, section 3): liquidity providers, which place limit orders
around the midpoint, and liquidity takers, which place market orders. Every later agent builds on
one of these two.

Also here: AgentType (D27), which gives agents different speeds and order sizes. What every agent
shares (its turn, the coin it flips, and act) is in base.py (D48).
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional

from abm.agents.base import Conditions, TradingAgent, is_turn  # noqa: F401  (is_turn: older imports)
from abm.orderbook import OrderBook, Side, OrderResult


@dataclass(frozen=True)
class AgentType:
    """How often an agent gets a chance to act, and how big its orders are.

    interval = 1, size = 1 is the paper's agent: a chance to act every step, one unit per order.
    An agent with interval k only gets its chance every k-th step. With size = interval (1 unit every
    step, 2 units every 2 steps, 4 units every 4 steps) every type trades the same number of units
    per step on average, so the types differ in speed and lumpiness but not in volume."""
    interval: int = 1
    size: int = 1

    def __post_init__(self):
        if self.interval < 1 or self.size < 1:
            raise ValueError("interval and size must both be at least 1")


@dataclass
class LiquidityProvider(TradingAgent):
    '''
    The liquidity provider only submits limit orders around the midpoint.
    The midpoint is p_m = (p_a + p_b)/2, where p_a, p_b are best ask and best bid respectively.
    Before the book has a midpoint the start price p0 (1,000,000 ticks by default) is used instead.
    Initially only limit orders can be placed, to allow the order book to populate properly without instability.

    At every step each provider submits a limit order with probability alpha.
    P(bid) = 1-P(ask), and prices are offset from the midpoint by an exponential distribution (e^-{lambda})

    The providers and takers are IID, as the paper requires. So random decision each step regardless of the last decision.

    In the fast method of the simulation, the decisions to submit an order / cancel are made in one go,
    then attributed to individual agents (abm/turns.py). This avoids looping through all agents every
    step (slow). Either way the simulation then calls act; maybe_submit (the alpha draw, then submit)
    is the same for one agent on its own.
    '''
    agent_id: int
    alpha: float       # probability of submitting an order
    q_provider: float  # probability of entering on the bid side
    lambda_: float     # mean entry depth
    # interval, size and offset: see TradingAgent (base.py)

    @property
    def rate(self) -> float:
        return self.alpha

    def maybe_submit(self, book: OrderBook, timestamp: int, fallback_price: int, rng: random.Random,
                     lambda_: Optional[float] = None) -> Optional[int]:
        '''
        On its turn, with probability alpha, submit a limit order. "fallback_price" = price before there
        is a midpoint (beginning of sim). rng is the seeded random instance of the run.
        Returns the order_id if an order was submitted, else None.
        '''
        return self.submit(book, timestamp, fallback_price, rng, lambda_) if self.takes_turn(timestamp, rng) else None

    def submit(self, book: OrderBook, timestamp: int, fallback_price: int, rng: random.Random,
               lambda_: Optional[float] = None) -> int:
        '''
        Submit a limit order unconditionally: the part of maybe_submit that follows the alpha draw.
        Included as a separate function to allow fast simulation loop to decide how many providers act in a step in one go.
        Returns the order_id.

        lambda_, if given, replaces this agent's own mean entry depth for this one order. That is how the
        time-varying entry depth of Eq. 4 (paper Fig. 4) reaches every provider: the simulation works out
        lambda(t) each step and passes it in, in the same way as q_taker for the takers.
        '''
        mid = book.mid_price()
        reference_price = mid if mid is not None else fallback_price
        mean_depth = self.lambda_ if lambda_ is None else lambda_

        #Exponentially distributed entry depth, lambda_ is the mean. expovariate(1/mean) draws from an exponential distribution about the given mean.
        #Arg is rate, hence 1/mean.
        depth = rng.expovariate(1.0/mean_depth)

        side = Side.BID if rng.random() < self.q_provider else Side.ASK
        if side is Side.BID:
            price = int(round(reference_price-depth))
        else:
            price = int(round(reference_price+depth))

        return book.submit_limit_order(side, price, timestamp, agent_id=self.agent_id, quantity=self.size)

    def act(self, book: OrderBook, timestamp: int, conditions: Conditions,
            rng: random.Random) -> Optional[OrderResult]:
        """submit, with the start price and this step's lambda(t) (if any) from the conditions."""
        self.submit(book, timestamp, conditions.start_price, rng, lambda_=conditions.lambda_)
        return None


@dataclass
class LiquidityTaker(TradingAgent):
    '''
    The liquidity takers just submit market orders with probability mu.
    Probability of a buy order (so removing the cheapest ask) is given by q_taker, with sell order prob 1-q_taker.
    '''
    agent_id: int
    mu: float        #Probability of submitting a market order
    q_taker: float   # Probability of entering on the buy side
    # interval, size and offset: see TradingAgent (base.py)

    @property
    def rate(self) -> float:
        return self.mu

    def maybe_submit(self, book: OrderBook, timestamp: int, rng: random.Random,
                     q_taker: Optional[float] = None) -> Optional[OrderResult]:
        """On its turn, with probability mu, submit a market order. None if it did not act."""
        return self.submit(book, timestamp, rng, q_taker) if self.takes_turn(timestamp, rng) else None

    def submit(self, book: OrderBook, timestamp: int, rng: random.Random,
               q_taker: Optional[float] = None) -> OrderResult:
        '''
        Submit a market order unconditionally: the part of maybe_submit that follows the mu draw.

        q_taker, if given, replaces this agent's own q_taker for this one order. That is how a shared,
        time-varying buy probability (see buy_probability.py) reaches every taker: the simulation
        passes the current value in, so there is one q for the whole market at each step.
        '''
        q = self.q_taker if q_taker is None else q_taker
        side = Side.BID if rng.random() < q else Side.ASK

        result, _ = book.submit_market_order(side, timestamp, agent_id=self.agent_id, quantity=self.size)
        return result

    def act(self, book: OrderBook, timestamp: int, conditions: Conditions,
            rng: random.Random) -> Optional[OrderResult]:
        """submit, with this step's shared q(t) (if any) from the conditions."""
        return self.submit(book, timestamp, rng, q_taker=conditions.q)
