"""
Limit order book with price-time priority matching.

Based on the structure described in Preis, Golke, Paul & Schneider (2006),
"Multi-agent-based Order Book Model of financial markets", EPL 75, 510.

Prices are represented as integers (ticks), not floats, to avoid
floating-point comparison bugs in price-time priority matching.
"""

from __future__ import annotations

import heapq
import itertools
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Deque, Dict, List, Optional


class Side(Enum):
    """The two sides of the book: bids (buy orders) and asks (sell orders)."""
    BID = 1   # buy
    ASK = -1  # sell

    @property
    def opposite(self) -> "Side":
        return Side.ASK if self is Side.BID else Side.BID


class OrderResult(Enum):
    """
    Outcome of an incoming order (market or limit).
    EXECUTED: the whole order traded.
    NO_MATCH: none of it traded. A limit order then rests in the book; a market order found
              the opposite side empty.
    PARTIAL:  only possible for orders bigger than one unit: part of the order traded and part did
              not. A market order that used up the whole opposite side, or a limit order whose
              remainder now rests.
    """
    EXECUTED = 1
    NO_MATCH = 2
    PARTIAL = 3


# slots=True stores each order compactly (no per-order dict), and eq=False makes two orders "equal" only
# if they are the very same object. Both make the book faster, and neither changes what it does: order
# ids are unique, so two different orders were never equal anyway.
@dataclass(slots=True, eq=False)
class Order:
    """A single resting limit order. Market orders don't need to be
    represented as objects since they execute immediately and never rest."""
    order_id: int
    side: Side
    price: int          # price tick
    timestamp: int       # simulation step at which it was submitted
    agent_id: Optional[int] = None
    quantity: int = 1    # units still unfilled. Goes down as the order is partly filled; 1 in the base model


@dataclass
class Trade:
    """Record of an executed trade, for building price series / stats."""
    timestamp: int
    price: int
    aggressor_side: Side    # side of the order that triggered the trade
    resting_order_id: int
    resting_agent_id: Optional[int]
    aggressor_agent_id: Optional[int]
    quantity: int = 1       # units that changed hands in this trade
    aggressor_order_id: Optional[int] = None   # the incoming order; the fills of one order share it (D49)


@dataclass(slots=True)
class BookEvent:
    """One event of the book, reported to on_event after the book has changed (D50):
        "limit"    a limit order: `quantity` units at `price`, of which `rested` now rest in the book
                   (the rest traded at once, reported trade by trade through on_trade)
        "market"   a market order of `quantity` units, of which `traded` traded
        "cancel"   a resting order taken out whole: `quantity` units at `price`
    """
    kind: str
    side: Side
    price: Optional[int]
    quantity: int
    order_id: int
    timestamp: int
    rested: int = 0
    traded: int = 0


@dataclass
class MatchResult:
    """Outcome of an incoming order, and how much of it did not trade (for a limit order, the part
    that now rests in the book). For a limit order that doesn't cross the spread, that is the whole order."""
    result: OrderResult
    remaining: int       # units of the incoming order that did not trade (0 if it was filled completely)


class BookSide:
    """
    One side of the book (all the bids, or all the asks).

    levels maps each occupied price to a deque of the orders resting there, oldest first. Trades take
    from the left of a deque and new orders join on the right, which gives time priority within a price.
    A price is deleted from levels as soon as its deque is empty.

    A heap of prices finds the best price quickly. heapq only provides a min-heap, so for bids the heap
    stores -price (the highest bid then comes first); for asks it stores the price itself. The heap holds
    one entry per price level, pushed when the level is created. An entry whose level has since emptied
    is not removed straight away: best() drops it once it reaches the top. If stale entries make the heap
    more than 2 x the number of levels + 64, it is rebuilt from the levels.

    n_orders and volume are running totals (orders resting, and units resting). They are changed only by
    add, fill_front and remove, so they never need recounting.
    """

    def __init__(self, side: Side) -> None:
        self.side = side
        self.levels: Dict[int, Deque[Order]] = {}
        self.heap: List[int] = []
        self._heap_sign = -1 if side is Side.BID else 1   # heap key = _heap_sign * price
        self.n_orders = 0
        self.volume = 0

    def best(self) -> Optional[int]:
        """Best price on this side (highest bid or lowest ask), or None if this side is empty."""
        heap = self.heap
        while heap:
            price = self._heap_sign * heap[0]
            if self.levels.get(price):
                return price
            heapq.heappop(heap)  # stale entry, discard
        return None

    def add(self, order: Order) -> None:
        """Rest an order at the back of the queue at its price."""
        new_level = order.price not in self.levels
        self.levels.setdefault(order.price, deque()).append(order)
        # setdefault returns the deque already at this price, or puts a new empty one there first.
        self.n_orders += 1
        self.volume += order.quantity

        # A price only needs a heap entry when its level is created; pushing one per order
        # grew the heap without bound.
        if new_level:
            heapq.heappush(self.heap, self._heap_sign * order.price)
            if len(self.heap) > 2 * len(self.levels) + 64:
                self.heap = [self._heap_sign * p for p in self.levels]   # drop stale entries
                heapq.heapify(self.heap)

    def fill_front(self, price: int, quantity: int) -> Optional[Order]:
        """Take `quantity` units off the oldest order at `price`. If that fills the order completely,
        it leaves the queue (and the level, if it was the last one there) and is returned. A partly
        filled order stays at the front, so it keeps its time priority, and None is returned."""
        queue = self.levels[price]
        order = queue[0]
        order.quantity -= quantity
        self.volume -= quantity
        if order.quantity > 0:
            return None
        queue.popleft()
        if not queue:
            del self.levels[price]
        self.n_orders -= 1
        return order

    def remove(self, order: Order) -> None:
        """Take a resting order out of the book whole (cancellation), with whatever is left of it.
        Raises KeyError or ValueError if the order is not resting here, which would mean the book's
        records disagree with each other."""
        queue = self.levels[order.price]
        queue.remove(order)  # O(k) in level depth; fine for typical depths
        if not queue:
            del self.levels[order.price]
        self.n_orders -= 1
        self.volume -= order.quantity

    def depth_at(self, price: int) -> int:
        return sum(o.quantity for o in self.levels.get(price, ()))

    def depth_profile(self) -> Dict[int, int]:
        return {p: sum(o.quantity for o in q) for p, q in self.levels.items()}

    def order_ids(self) -> List[int]:
        """Ids of every order on this side, level by level (in the order the levels were created),
        oldest first within each level."""
        return [o.order_id for q in self.levels.values() for o in q]


class OrderBook:
    """
    Central limit order book for a single asset: two BookSides (bids and asks), the matching engine,
    and the records shared by both sides (order ids, the trade count and the optional trade log).
    """

    def __init__(self, keep_trades: bool = True, on_trade: Optional[Callable[[Trade], None]] = None,
                 on_event: Optional[Callable[[BookEvent], None]] = None) -> None:
        """
        keep_trades=False stops the book storing a Trade object per trade (self.trades stays empty;
        self.n_trades still counts them). A 10^6-step run executes millions of trades, so long runs
        that don't need the full record should turn this off.
        on_trade, if given, is called with every trade (a Trade) as it happens, before the book is
        changed by that trade, so anything it reads from the book is the state just before the trade.
        on_event, if given, is called once at the end of every limit order, market order and
        cancellation (a BookEvent), after the book has changed, so anything it reads is the state just
        after the event (D50). Neither uses random numbers, so neither changes a run.
        """
        self._sides: Dict[Side, BookSide] = {Side.BID: BookSide(Side.BID), Side.ASK: BookSide(Side.ASK)}
        # The price levels of each side, under shorter names. These are the same dict objects as in
        # the BookSides, so they always agree.
        self.bids: Dict[int, Deque[Order]] = self._sides[Side.BID].levels
        self.asks: Dict[int, Deque[Order]] = self._sides[Side.ASK].levels

        self._order_lookup: Dict[int, Order] = {}   # order_id -> Order, for cancellation

        # Resting order ids (both sides) as an indexable list (with id -> position), so that a uniformly
        # random subset can be drawn in O(k). Removal swaps the last id into the gap, to avoid shifting the whole list.
        self._resting_ids: List[int] = []
        self._resting_pos: Dict[int, int] = {}
        self._id_counter = itertools.count(1)

        self.trades: List[Trade] = []
        self.n_trades = 0            # number of trades, whatever their size
        self.volume_traded = 0       # units traded (equal to n_trades while every order is one unit)
        self._keep_trades = keep_trades
        self._on_trade = on_trade
        self._on_event = on_event

    def _next_order_id(self) -> int:
        return next(self._id_counter)

    # ------------------------------------------------------------------ #
    # Best price / spread queries
    # ------------------------------------------------------------------ #

    def best_bid(self) -> Optional[int]:
        """Highest bid, or None if there are no bids."""
        return self._sides[Side.BID].best()

    def best_ask(self) -> Optional[int]:
        """Lowest ask, or None if there are no asks."""
        return self._sides[Side.ASK].best()

    def spread(self) -> Optional[int]:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is None or ba is None:
            return None
        return ba - bb

    def mid_price(self) -> Optional[float]:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is None or ba is None:
            return None
        return (bb + ba) / 2.0

    # ------------------------------------------------------------------ #
    # Depth / book state introspection
    # ------------------------------------------------------------------ #

    def depth_at(self, side: Side, price: int) -> int:
        """Number of resting units at one price level on one side (the sizes of the orders there, added up).
        Faster than depth_profile() when only one level is needed."""
        return self._sides[side].depth_at(price)

    def depth_profile(self, side: Side) -> Dict[int, int]:
        """Number of resting units at each occupied price level on one side."""
        return self._sides[side].depth_profile()

    def total_orders(self) -> int:
        """Number of resting orders, whatever their size. This is what cancellation works on: an order
        is cancelled as a whole."""
        return len(self._order_lookup)

    def total_volume(self) -> int:
        """Number of resting units: the sizes of all resting orders added up."""
        return self._sides[Side.BID].volume + self._sides[Side.ASK].volume

    def orders_on(self, side: Side) -> int:
        """Number of resting orders on one side."""
        return self._sides[side].n_orders

    def volume_on(self, side: Side) -> int:
        """Number of resting units on one side."""
        return self._sides[side].volume

    # ------------------------------------------------------------------ #
    # Submitting orders
    # ------------------------------------------------------------------ #

    def submit_limit_order(
        self, side: Side, price: int, timestamp: int, agent_id: Optional[int] = None, quantity: int = 1
    ) -> int:
        """
        Submit a limit order. If it crosses the spread (marketable limit
        order) it executes immediately against resting orders, same as the
        paper's model. Any unexecuted remainder rests in the book.
        Returns the order_id (useful for later cancellation, even if the
        order fully executed and the id is now just a historical reference).

        quantity is the size of the order in units (1 in the base model). A bigger order rests as ONE
        order with that size: it keeps its place in the queue while it is filled bit by bit, and
        cancel_order removes whatever is left of it in one go.
        """
        if quantity < 1:
            raise ValueError("quantity must be at least 1")
        order_id = self._next_order_id()
        match = self._match_incoming(
            side=side, price=price, timestamp=timestamp,
            agent_id=agent_id, order_id=order_id, is_market_order=False, quantity=quantity,
        )
        if match.remaining > 0:
            self._rest_order(Order(order_id, side, price, timestamp, agent_id, quantity=match.remaining))
        if self._on_event is not None:
            self._on_event(BookEvent("limit", side, price, quantity, order_id, timestamp,
                                     rested=match.remaining, traded=quantity - match.remaining))
        return order_id

    def submit_market_order(
        self, side: Side, timestamp: int, agent_id: Optional[int] = None, quantity: int = 1
    ) -> tuple[OrderResult, int]:
        """
        Submit a market order. Executes immediately against the best
        available opposite-side price(s). If the book on the opposite side
        is empty, the order fails to execute, and is reported back via OrderResult.

        Returns (OrderResult, order_id). order_id is still returned on failure (more data).

        quantity is the size of the order in units (1 in the base model). A bigger order takes the best
        price first, then the next best, and so on until it is filled. If the opposite side runs out
        first, the result is PARTIAL (or NO_MATCH if nothing traded at all) and the unfilled part is
        dropped: a market order never rests. volume_traded shows how many units did trade.
        """
        if quantity < 1:
            raise ValueError("quantity must be at least 1")
        order_id = self._next_order_id()
        match = self._match_incoming(
            side=side, price=None, timestamp=timestamp,
            agent_id=agent_id, order_id=order_id, is_market_order=True, quantity=quantity,
        )
        if self._on_event is not None:
            self._on_event(BookEvent("market", side, None, quantity, order_id, timestamp,
                                     traded=quantity - match.remaining))
        return match.result, order_id

    def _rest_order(self, order: Order) -> None:
        """Put an order in the book and in the records used for cancellation."""
        self._sides[order.side].add(order)
        self._order_lookup[order.order_id] = order
        # The id goes at the end of _resting_ids, so its position is the list's length before appending.
        self._resting_pos[order.order_id] = len(self._resting_ids)
        self._resting_ids.append(order.order_id)

    def _forget(self, order_id: int) -> Optional[Order]:
        """Drop a resting order (matched or cancelled) from the records used for cancellation.
        Returns the Order, or None if it wasn't resting. The BookSide is updated separately."""
        order = self._order_lookup.pop(order_id, None)
        if order is None:
            return None
        pos = self._resting_pos.pop(order_id)
        last_id = self._resting_ids.pop()
        if last_id != order_id:              # move the last id into the freed slot
            self._resting_ids[pos] = last_id
            self._resting_pos[last_id] = pos
        return order

    # ------------------------------------------------------------------ #
    # Matching engine core
    # ------------------------------------------------------------------ #

    def _match_incoming(
        self,
        side: Side,
        price: Optional[int],
        timestamp: int,
        agent_id: Optional[int],
        order_id: int,
        is_market_order: bool,
        quantity: int = 1,
    ) -> MatchResult:
        """
        Attempt to match an incoming order (market or marketable limit)
        against the opposite side of the book, walking through price
        levels if necessary (this is where price impact / slippage for
        larger orders shows up: an order of one unit consumes at most one
        resting unit, a bigger order can work through several orders and levels).

        Returns MatchResult with:
            result: OrderResult.EXECUTED if the whole order traded
                    OrderResult.PARTIAL if only part of it traded
                    OrderResult.NO_MATCH if none of it traded
            remaining: units that did not trade. For a limit order these rest in the orderbook; for a market order they are dropped.
        """
        opposite = self._sides[side.opposite]
        remaining = quantity

        while remaining > 0:
            best_opposite = opposite.best()
            if best_opposite is None:
                # opposite side of book is empty -- market order can't fill (any further),
                # limit order has nothing (more) to match against
                break

            if not is_market_order:   # a market order always crosses; a limit order only up to its price
                assert price is not None
                crosses = price >= best_opposite if side is Side.BID else price <= best_opposite
                if not crosses:
                    break  # the unmatched remainder of a limit order rests in the book

            resting_order = opposite.levels[best_opposite][0]  # time priority: oldest order at this price

            # Trade as much as both orders allow: the whole resting order, or only part of it if the
            # incoming order is smaller. With unit orders this is always exactly 1.
            traded = min(remaining, resting_order.quantity)
            # Record the trade first: on_trade may read the book, and must see it as it was before this fill.
            self._execute_trade(
                timestamp=timestamp,
                price=best_opposite,
                aggressor_side=side,
                resting_order=resting_order,
                aggressor_agent_id=agent_id,
                quantity=traded,
                aggressor_order_id=order_id,
            )
            remaining -= traded
            filled = opposite.fill_front(best_opposite, traded)
            if filled is not None:
                self._forget(filled.order_id)

        if remaining == 0:
            return MatchResult(OrderResult.EXECUTED, remaining=0)
        if remaining == quantity:
            return MatchResult(OrderResult.NO_MATCH, remaining=remaining)
        return MatchResult(OrderResult.PARTIAL, remaining=remaining)

    def _execute_trade(
        self, timestamp: int, price: int, aggressor_side: Side,
        resting_order: Order, aggressor_agent_id: Optional[int], quantity: int = 1,
        aggressor_order_id: Optional[int] = None,
    ) -> None:
        self.n_trades += 1
        self.volume_traded += quantity
        if self._on_trade is None and not self._keep_trades:
            return
        trade = Trade(
            timestamp=timestamp,
            price=price,
            aggressor_side=aggressor_side,
            resting_order_id=resting_order.order_id,
            resting_agent_id=resting_order.agent_id,
            aggressor_agent_id=aggressor_agent_id,
            quantity=quantity,
            aggressor_order_id=aggressor_order_id,
        )
        if self._on_trade is not None:
            self._on_trade(trade)
        if self._keep_trades:
            self.trades.append(trade)

    # ------------------------------------------------------------------ #
    # Cancellation
    # ------------------------------------------------------------------ #

    def cancel_order(self, order_id: int) -> bool:
        """Remove a resting order from the book. Returns False if the
        order_id doesn't exist (already matched or already cancelled)."""
        order = self._forget(order_id)
        if order is None:
            return False
        self._sides[order.side].remove(order)
        if self._on_event is not None:
            self._on_event(BookEvent("cancel", order.side, order.price, order.quantity, order_id, order.timestamp))
        return True

    def sample_resting_order_ids(self, k: int, rng) -> List[int]:
        """k distinct resting order ids chosen uniformly at random (both sides), in O(k).
        rng is a random.Random."""
        return rng.sample(self._resting_ids, k)

    def resting_order_ids(self, side: Side) -> List[int]:
        """All order_ids currently resting on one side -- used by the per-step cancellation sweep
        (each order cancelled with probability delta) in the 'agents' method."""
        return self._sides[side].order_ids()
