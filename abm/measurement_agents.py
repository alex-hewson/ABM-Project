"""
Measurement agents (docs/measurement_agents/decisions.md, D47): every measure in the model is an agent
of its own.

A measurement agent places no orders and uses no random numbers, so it cannot change a run. It
observes once at the end of every step, after all trading, and publishes what it measures: for other
agents to read, and as a record for the analysis. Agents that act during a step still read the live
book directly (the best price or mid-price at the moment they act); the measurement agents give what
is measured over time.

    QueueAgent         the book: units at each best price, orders and units on each side, the number
                       of orders, the book's shape (Fig. 2b), and the units at every price level
    MidPriceAgent      the mid-price
    VolatilityAgent    the recent volatility of the mid-price and its ratio R to the long-run level
                       (D39); read by the volatility providers, whose depth rule turns R into a depth
    TrendAgent         each momentum order's predicted price move; read by the momentum traders
    EventRecorder      every trade, as it happens: its step, price and the mid-price just before it
    EventSummariser    summaries of the trade prices over blocks of steps, from the recorder's log
    QuoteTape          the trade and best-quote rows of every book event, measured in timestamp
                       batches by analysis/queue_dynamics.py, as for the E-mini (D50)

At the end of a step they observe in this order: event recorder, queue agent, mid-price agent,
volatility agent, trend agent, event summariser, so each reads up-to-date measures.
"""

from __future__ import annotations

import math
from collections import deque
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import numpy as np

from abm.orderbook import BookEvent, OrderBook, Side, Trade
from analysis.queue_dynamics import QueueMeter, RowBatcher

if TYPE_CHECKING:                       # only for type hints: abm.agents.volatility_provider imports the agents
    from abm.agents.volatility_provider import VolatilitySettings


class QueueAgent:
    """Knows the queues of the book at the end of each step.

    Always published and recorded: the number of resting orders. With record_sides: the best bid and
    ask, the units at each, and the orders and units on each side (NaN best prices while a side is
    empty). With snapshot_from: the book's shape, the units resting at each half-tick distance from
    the mid-price, added up over snapshots every snapshot_every steps from that step (paper Fig. 2b).
    With keep_levels: the units at every price level on both sides, published (not recorded) as
    `levels`, for agents that need the whole book."""

    def __init__(self, n_steps: int, record_sides: bool = False, snapshot_from: Optional[int] = None,
                 snapshot_every: int = 1, keep_levels: bool = False):
        self.record_sides = record_sides
        self.snapshot_from = snapshot_from
        self.snapshot_every = snapshot_every
        self.keep_levels = keep_levels
        # Published.
        self.total_orders = 0
        self.best_bid: Optional[int] = None
        self.best_ask: Optional[int] = None
        self.levels: Dict[Side, Dict[int, int]] = {Side.BID: {}, Side.ASK: {}}
        # Recorded.
        self.total_orders_series: List[int] = []
        n = n_steps if record_sides else 0
        self.best_bid_series, self.best_ask_series = np.full(n, np.nan), np.full(n, np.nan)
        self.n_bids_series, self.n_asks_series = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
        self.bid_volume_series, self.ask_volume_series = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
        self.best_bid_size_series, self.best_ask_size_series = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
        self.depth_sum: Dict[int, int] = {}
        self.n_snapshots = 0

    def observe(self, book: OrderBook, step: int) -> None:
        self.total_orders = book.total_orders()
        self.total_orders_series.append(self.total_orders)
        self.best_bid, self.best_ask = book.best_bid(), book.best_ask()
        if self.record_sides:
            if self.best_bid is not None:
                self.best_bid_series[step] = self.best_bid
                self.best_bid_size_series[step] = book.depth_at(Side.BID, self.best_bid)
            if self.best_ask is not None:
                self.best_ask_series[step] = self.best_ask
                self.best_ask_size_series[step] = book.depth_at(Side.ASK, self.best_ask)
            self.n_bids_series[step] = book.orders_on(Side.BID)
            self.n_asks_series[step] = book.orders_on(Side.ASK)
            self.bid_volume_series[step] = book.volume_on(Side.BID)
            self.ask_volume_series[step] = book.volume_on(Side.ASK)
        if self.keep_levels:
            self.levels = {side: book.depth_profile(side) for side in (Side.BID, Side.ASK)}
        if (self.snapshot_from is not None and step >= self.snapshot_from
                and (step - self.snapshot_from) % self.snapshot_every == 0):
            self.n_snapshots += self._add_snapshot(book)

    def _add_snapshot(self, book: OrderBook) -> int:
        """Add the book's current shape, keyed by half-tick distance from the mid-price (negative for
        bids, positive for asks), to depth_sum. Returns 1 if a snapshot was taken, 0 if a side of the
        book is empty (no mid-price)."""
        if self.best_bid is None or self.best_ask is None:
            return 0
        mid2 = self.best_bid + self.best_ask   # twice the mid-price, so the keys stay whole numbers
        for side in (Side.BID, Side.ASK):
            for price, units in book.depth_profile(side).items():
                key = 2 * price - mid2
                self.depth_sum[key] = self.depth_sum.get(key, 0) + units
        return 1


class MidPriceAgent:
    """Publishes the mid-price at the end of each step (None while a side of the book is empty) and
    records it."""

    def __init__(self):
        self.mid: Optional[float] = None
        self.series: List[Optional[float]] = []

    def observe(self, book: OrderBook, step: int) -> None:
        self.mid = book.mid_price()
        self.series.append(self.mid)


class FadingMean:
    """An exponentially weighted mean whose average age is `age` steps (weight 1/age per new value),
    starting as a plain mean of everything so far until 1/count falls to that weight."""

    def __init__(self, age: float):
        self.weight = 1.0 / age
        self.count = 0
        self.value = 0.0

    def add(self, x: float) -> None:
        self.count += 1
        w = max(1.0 / self.count, self.weight)
        self.value += w * (x - self.value)


class VolatilityAgent:
    """Measures the recent volatility of the mid-price and publishes its ratio R to the long-run level
    (D39), from the mid-price agent at the end of each step. Only the measuring settings are used
    (measure, k, window, memory, long_memory); the depth rule is the volatility providers' own.

        one change          the mid-price now minus the mid-price k steps ago
        recent volatility   from the changes in the last W steps: their standard deviation ("std") or
                            their mean absolute size ("abs"), over a fixed window or a fading one with
                            the same average age (W/2 steps)
        R                   recent volatility / its long-run average (a fading average with an average
                            age of long_memory/2 steps); 1 until W - k changes have been seen"""

    def __init__(self, settings: "VolatilitySettings", mid_agent: Optional[MidPriceAgent] = None):
        self.s = settings
        self.mid_agent = mid_agent
        self.mids: deque = deque(maxlen=settings.k + 1)
        self.n_changes = 0
        self.needed = settings.window - settings.k        # changes before R moves away from 1
        if settings.memory == "fixed":
            self.changes: deque = deque(maxlen=self.needed)
            self.sum = self.sum_sq = self.sum_abs = 0.0
        else:
            age = settings.window / 2
            self.mean, self.mean_sq, self.mean_abs = FadingMean(age), FadingMean(age), FadingMean(age)
        self.long_run = FadingMean(settings.long_memory / 2)
        self.ratio = 1.0

    def observe(self, book: OrderBook, step: int) -> None:
        self.update(self.mid_agent.mid)

    def update(self, mid: Optional[float]) -> None:
        """Take in the mid-price at the end of a step (None, a side of the book empty, is skipped) and
        update R for the next step."""
        if mid is None:
            return
        self.mids.append(mid)
        if len(self.mids) <= self.s.k:
            return
        change = self.mids[-1] - self.mids[0]
        self.n_changes += 1
        if self.s.memory == "fixed":
            if len(self.changes) == self.changes.maxlen:
                old = self.changes[0]
                self.sum -= old
                self.sum_sq -= old * old
                self.sum_abs -= abs(old)
            self.changes.append(change)
            self.sum += change
            self.sum_sq += change * change
            self.sum_abs += abs(change)
        else:
            self.mean.add(change)
            self.mean_sq.add(change * change)
            self.mean_abs.add(abs(change))
        if self.n_changes < self.needed:
            return
        recent = self.recent()
        reference = self.long_run.value if self.long_run.count else 0.0
        self.ratio = recent / reference if reference > 0 else 1.0
        self.long_run.add(recent)

    def recent(self) -> float:
        """The recent volatility, by the chosen measure."""
        if self.s.memory == "fixed":
            n = len(self.changes)
            mean, mean_sq, mean_abs = self.sum / n, self.sum_sq / n, self.sum_abs / n
        else:
            mean, mean_sq, mean_abs = self.mean.value, self.mean_sq.value, self.mean_abs.value
        if self.s.measure == "abs":
            return mean_abs
        return math.sqrt(max(mean_sq - mean * mean, 0.0))


class TrendReader:
    """Reads the recent trend for momentum traders of order 1, 2 and 3.

    Fitting a polynomial of degree d through the last `window` prices by least squares and carrying
    it `horizon` steps forward is the same as taking a fixed weighted sum of those prices. The weights
    are worked out once here, so each step only needs one dot product per order."""

    def __init__(self, window: int = 10, horizon: Optional[int] = None):
        if window < 4:
            raise ValueError("window must be at least 4 steps (a curve with three derivatives needs four points)")
        self.window = window
        self.horizon = window if horizon is None else horizon
        if self.horizon < 1:
            raise ValueError("horizon must be at least 1 step")
        times = np.arange(-(window - 1), 1, dtype=float)       # oldest ... latest (= 0)
        self.weights: Dict[int, np.ndarray] = {}
        for order in (1, 2, 3):
            powers = np.vander(times, order + 1, increasing=True)          # 1, t, t^2, ...
            fit = np.linalg.pinv(powers)                                     # prices -> coefficients
            ahead = self.horizon ** np.arange(1, order + 1, dtype=float)     # h, h^2, ... (the constant cancels)
            self.weights[order] = ahead @ fit[1:]

    def predicted_move(self, prices: Sequence[float], order: int) -> float:
        """Predicted change of the price `horizon` steps ahead, from the last `window` prices (oldest
        first), for a trader that sees `order` derivatives."""
        return float(np.dot(self.weights[order], prices))


class TrendAgent:
    """Publishes, for each momentum order, the price move predicted from the mid-prices at the end of
    the last `window` steps (0 until the window has filled), and records it. `full` says whether the
    window has filled. The values published at the end of a step are the ones the momentum traders use
    in the next step."""

    def __init__(self, window: int, orders: Sequence[int], n_steps: int, mid_agent: Optional[MidPriceAgent] = None):
        self.reader = TrendReader(window)
        self.orders = list(orders)
        self.mid_agent = mid_agent
        self.recent: deque = deque(maxlen=window)
        self.full = False
        self.moves: Dict[int, float] = {order: 0.0 for order in self.orders}
        # The moves published at the end of each step.
        self.published = {order: np.zeros(n_steps) for order in self.orders}

    def observe(self, book: OrderBook, step: int) -> None:
        mid = self.mid_agent.mid
        if mid is not None:
            self.recent.append(mid)
        self.full = len(self.recent) == self.recent.maxlen
        for order in self.orders:
            self.moves[order] = self.reader.predicted_move(self.recent, order) if self.full else 0.0
            self.published[order][step] = self.moves[order]

    def series_in_force(self) -> Dict[int, np.ndarray]:
        """The move each order's traders used in each step: the one published at the end of the step
        before (0 in the first step)."""
        return {order: np.concatenate(([0.0], values[:-1])) for order, values in self.published.items()}


class EventRecorder:
    """Records every trade as it happens: the book calls `on_trade` with each fill (a Trade) before it
    changes, so the quote read then is the one just before the trade. Trades before the first step
    (the pre-opening) are not kept.

    At the end of a step it hands over that step's trade prices as `step_prices`, for the event
    summariser. With keep_log, it also keeps, for every fill, its step, price, size, the side of the
    incoming order (+1 buy, -1 sell) and that order's id, and the quote just before the fill: the
    mid-price (D43), the spread and the units at the best bid and ask (D49). Where a side of the book
    is empty, the mid-price and spread are NaN and that side's units are 0."""

    def __init__(self, book: Optional[OrderBook] = None, keep_log: bool = False):
        self.book = book
        self.keep_log = keep_log
        self.step = -1                       # the step being run; -1 in the pre-opening
        self._current: List[int] = []        # prices of the trades so far in this step
        self.step_prices: List[int] = []     # published at the end of a step
        self.trade_steps: List[int] = []
        self.trade_prices: List[int] = []
        self.trade_mids: List[float] = []
        self.trade_sizes: List[int] = []
        self.trade_sides: List[int] = []
        self.trade_orders: List[int] = []
        self.trade_spreads: List[float] = []
        self.trade_bid_sizes: List[int] = []
        self.trade_ask_sizes: List[int] = []

    def begin_step(self, step: int) -> None:
        self.step = step
        self._current = []

    def on_trade(self, trade: Trade) -> None:
        if self.step < 0:
            return
        self._current.append(trade.price)
        if self.keep_log:
            book = self.book
            self.trade_steps.append(self.step)
            self.trade_prices.append(trade.price)
            mid = book.mid_price()
            self.trade_mids.append(float("nan") if mid is None else float(mid))
            self.trade_sizes.append(trade.quantity)
            self.trade_sides.append(trade.aggressor_side.value)
            self.trade_orders.append(trade.aggressor_order_id)
            bid, ask = book.best_bid(), book.best_ask()
            self.trade_spreads.append(float("nan") if bid is None or ask is None else float(ask - bid))
            self.trade_bid_sizes.append(0 if bid is None else book.depth_at(Side.BID, bid))
            self.trade_ask_sizes.append(0 if ask is None else book.depth_at(Side.ASK, ask))

    def observe(self, book: OrderBook, step: int) -> None:
        self.step_prices = self._current


class EventSummariser:
    """Summarises the trade prices over blocks of `block` steps (1 by default), from the event
    recorder's log: the first, last, median and mean price of the trades in each block, NaN for a block
    with no trade. The median of an even number of trades is the upper of the two middle values."""

    NAMES = ("first", "last", "median", "mean")

    def __init__(self, recorder: EventRecorder, n_steps: int, block: int = 1):
        if block < 1:
            raise ValueError("block must be at least 1 step")
        self.recorder = recorder
        self.block = block
        self.n_steps = n_steps
        n_blocks = -(-n_steps // block)
        self.summaries = {name: np.full(n_blocks, np.nan) for name in self.NAMES}
        self._prices: List[int] = []

    def observe(self, book: OrderBook, step: int) -> None:
        self._prices.extend(self.recorder.step_prices)
        if (step + 1) % self.block and step + 1 < self.n_steps:
            return                           # the block is not over yet (the last block may be shorter)
        prices = self._prices
        if prices:
            b = step // self.block
            self.summaries["first"][b] = prices[0]
            self.summaries["last"][b] = prices[-1]
            self.summaries["median"][b] = sorted(prices)[len(prices) // 2]
            self.summaries["mean"][b] = sum(prices) / len(prices)
        self._prices = []


class QuoteTape:
    """The model's tape of trades and best quotes, as in the E-mini file, measured as it is written
    (docs/queue_dynamics/decisions.md, D50).

    Every limit order, market order and cancellation is one event with its own timestamp (a counter of
    events); every fill of a market order is a trade row with its order's timestamp; after every event
    that changes the best bid, the best ask or the units at either, a quote row. The rows go straight to
    one RowBatcher and QueueMeter (analysis/queue_dynamics.py) per entry of `groups`: with a group of k,
    the timestamp is the event counter // k, so k events make one batch (the grouping check of D50).
    Nothing is kept but the meters' sums.

    It starts at step start_step (so the first steps of a run can be left out). With keep_truth it also
    keeps every event with the quote just before it, for checking the batch method against the
    events themselves. It uses no random numbers, so it does not change a run."""

    def __init__(self, groups: Sequence[int] = (1,), start_step: int = 0, keep_truth: bool = False):
        if not groups or any(k < 1 for k in groups):
            raise ValueError("every group must be at least 1 event")
        self.groups = list(groups)
        self.start_step = start_step
        self.meters = {k: QueueMeter(unit=1.0, keep_log=keep_truth and k == 1) for k in self.groups}
        self.batchers = {k: RowBatcher(self.meters[k]) for k in self.groups}
        self.book: Optional[OrderBook] = None
        self.active = False
        self.n_events = 0
        self.last_quote = None
        self.keep_truth = keep_truth
        self.events: List[tuple] = []        # with keep_truth: (timestamp, BookEvent, quote before it)
        self.fills: List[tuple] = []         # with keep_truth: (timestamp, price, size, aggressor side)

    def _quote(self):
        book = self.book
        bid, ask = book.best_bid(), book.best_ask()
        nan = float("nan")
        return (nan if bid is None else float(bid), 0.0 if bid is None else float(book.depth_at(Side.BID, bid)),
                nan if ask is None else float(ask), 0.0 if ask is None else float(book.depth_at(Side.ASK, ask)))

    def begin_step(self, step: int) -> None:
        if not self.active and step >= self.start_step:
            self.active = True
            self.last_quote = self._quote()
            for batcher in self.batchers.values():
                batcher.set_state(self.last_quote)

    def on_trade(self, trade: Trade) -> None:
        if not self.active:
            return
        for k, batcher in self.batchers.items():
            batcher.trade(self.n_events // k, float(trade.price), float(trade.quantity))
        if self.keep_truth:
            self.fills.append((self.n_events, trade.price, trade.quantity, trade.aggressor_side.value))

    def on_event(self, event: BookEvent) -> None:
        if not self.active:
            return
        quote = self._quote()
        if self.keep_truth:
            self.events.append((self.n_events, event, self.last_quote))
        if quote != self.last_quote:
            for k, batcher in self.batchers.items():
                batcher.quote(self.n_events // k, quote)
            self.last_quote = quote
        self.n_events += 1

    def observe(self, book: OrderBook, step: int) -> None:
        pass                                 # it measures event by event, not at the end of a step

    def summaries(self) -> Dict[int, dict]:
        """The meters' sums, one per group, after handing over the last batch."""
        for batcher in self.batchers.values():
            batcher.flush()
        return {k: m.summary() for k, m in self.meters.items()}
