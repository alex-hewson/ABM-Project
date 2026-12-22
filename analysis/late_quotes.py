"""
Do the E-mini's quotes arrive at the same time as the trades that caused them? (docs/queue_dynamics/
decisions.md, D50.)

D50 takes each timestamp as one batch. If a trade's quote update has a slightly later timestamp, the
trade's own batch shows no change in the queue, which counts as net limit orders equal to the trade, and
the quote's batch then counts as net cancellations. A quote that comes slightly before its trade does
the same the other way round. LateQuoteCheck is fed the same batches as the QueueMeter and counts:

    trades at the best price   one per batch and side with T > 0 units traded at that side's best price:
                               did that side's quote change in the same batch, and did the queue fall
                               by exactly T?
    unmatched trades           those whose side did not change in their batch.
      late                     how long until that side next changes, and whether the queue then falls by
                               exactly the traded units (this trade's, all unmatched trades' since the
                               side last changed, or those and the units traded in the changing batch)
      early                    how long since that side last changed, and whether the queue then fell by
                               exactly the units of the first unmatched trade after it
      control                  the same two questions about the opposite side, which the trade did not
                               touch: how often the units agree by chance
    emptied queues             the units in queues that emptied, and how many were traded: in the same
                               batch; or also in unmatched trades up to a time window before, and in
                               trades at the old price up to the window after, while the price has not
                               come back. The rest was cancelled. With a longer window more trades are
                               counted, so the part cancelled can only fall.

The check found that they often arrive later (D50), so LateQuoteMatcher puts a trade and its late quote
into the same batch before the QueueMeter measures them.

Keys are timestamps in nanoseconds. Only sums are kept.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import deque
from typing import List, Optional, Sequence, Tuple

import numpy as np

from analysis.queue_dynamics import ASK, BID, BIN_LOWER, N_BINS, Quote, v_bin, valid

WINDOWS = np.array([10 ** k for k in range(3, 10)], dtype=np.int64)      # 1 microsecond to 1 second, in ns
_WINDOWS = WINDOWS.tolist()                                              # the same as a list, which is faster to search
WINDOW_NAMES = ("1 us", "10 us", "100 us", "1 ms", "10 ms", "100 ms", "1 s")
N_DELAYS = len(WINDOWS) + 1                                              # the last: longer than 1 second
COUNTS = ("batches", "keys_whole_us", "keys_whole_ms", "trades", "changed", "changed_exact", "unmatched",
          "unmatched_units", "never_changed", "early_asked")
DELAYS = ("late", "late_exact", "late_control", "late_control_exact",
          "early", "early_exact", "early_control", "early_control_exact")
MATCH_WINDOW = 100_000_000                                               # LateQuoteMatcher: 100 ms, in ns (D50)


def delay_bin(ns: int) -> int:
    """The first window that holds a delay (N_DELAYS - 1 if it is longer than all of them)."""
    return bisect_left(_WINDOWS, ns)


class LateQuoteMatcher:
    """Stands between a RowBatcher and its meters. Trades at a side's best price in a batch where that side
    does not change are moved to the batch in which that side next changes, if it comes within `window`
    nanoseconds; otherwise they stay where they are (the queue was refilled). The change in a queue is
    always net new orders less trades over the same stretch of time, so the units need not agree.

    Batches are passed on in their order, unchanged but for the trades, once no trade of theirs can still
    move. A trade that moves to a batch the meter leaves out (a crossed quote, a trade without a size) is
    left out with it."""

    def __init__(self, *meters, window: int = MATCH_WINDOW):
        self.meters = meters
        self.window = window
        self._batches: deque = deque()                       # [key, before, after, trades, bad_size], oldest first
        self._waiting: List[List[list]] = [[], []]           # per side: batches with trades waiting for it to change

    def add_batch(self, key, before: Quote, after: Quote, trades: Sequence[Tuple[float, float]],
                  bad_size: bool = False) -> None:
        batch = [int(key), before, after, list(trades), bad_size]
        self._batches.append(batch)
        usable = valid(before) and not bad_size
        for side in (BID, ASK):
            price = before[2 * side]
            if before[2 * side:2 * side + 2] != after[2 * side:2 * side + 2]:
                for earlier in self._waiting[side]:
                    if batch[0] - earlier[0] <= self.window:
                        batch[3] += [t for t in earlier[3] if t[0] == price]
                        earlier[3] = [t for t in earlier[3] if t[0] != price]
                self._waiting[side] = []
            elif usable and any(p == price for p, _ in trades):
                self._waiting[side].append(batch)
        while self._batches and batch[0] - self._batches[0][0] > self.window:
            self._pass_on()

    def _pass_on(self) -> None:
        batch = self._batches.popleft()
        for meter in self.meters:
            meter.add_batch(*batch)

    def end_segment(self) -> None:
        """A gap in the data: trades still waiting stay in their own batches."""
        while self._batches:
            self._pass_on()
        self._waiting = [[], []]
        for meter in self.meters:
            meter.end_segment()


class LateQuoteCheck:
    """Feed it batches through a RowBatcher, next to the QueueMeter (see the module docstring)."""

    def __init__(self, unit: float = 1.0):
        self.unit = float(unit)
        self.counts = {name: 0 for name in COUNTS}
        self.delays = {name: np.zeros(N_DELAYS) for name in DELAYS}
        self.emptied_units = np.zeros(N_BINS)                       # per bin of V, in units of `unit`
        self.traded_same = np.zeros(N_BINS)
        self.traded_within = np.zeros((len(WINDOWS), N_BINS))
        self._reset()

    def _reset(self) -> None:
        self._last: List[Optional[Tuple[int, float]]] = [None, None]      # per side: key and fall of its last change
        self._open: List[List[Tuple[int, float]]] = [[], []]              # per side: unmatched trades (key, units)
        self._control: List[List[Tuple[int, float]]] = [[], []]           # per side: the OTHER side's unmatched trades
        self._emptied: List[tuple] = []                                   # emptied queues whose window is still open

    def end_segment(self) -> None:
        """A gap in the data: nothing carries over."""
        self.counts["never_changed"] += len(self._open[BID]) + len(self._open[ASK])
        for queue in self._emptied:
            self._close(queue)
        self._reset()

    def add_batch(self, key, before: Quote, after: Quote, trades: Sequence[Tuple[float, float]],
                  bad_size: bool = False) -> None:
        if bad_size or not (valid(before) and valid(after)):
            self.end_segment()
            return
        key = int(key)
        c = self.counts
        c["batches"] += 1
        c["keys_whole_us"] += key % 1_000 == 0
        c["keys_whole_ms"] += key % 1_000_000 == 0
        if self._emptied:
            self._trades_after_emptying(key, after, trades)
        traded = [0.0, 0.0]
        for price, size in trades:
            if price == before[0]:
                traded[BID] += size
            elif price == before[2]:
                traded[ASK] += size
        changed = [before[:2] != after[:2], before[2:] != after[2:]]
        falls = [self._fall(side, before, after) for side in (BID, ASK)]
        emptied = [after[0] < before[0], after[2] > before[2]]

        for side in (BID, ASK):                                  # changes answer the trades waiting for them
            if changed[side]:
                self._answer(self._open[side], "late", key, falls[side], traded[side])
                self._answer(self._control[side], "late_control", key, falls[side], traded[side])
                if emptied[side]:
                    self._start_emptied(key, side, before, traded[side])
                self._open[side], self._control[side] = [], []
                self._last[side] = (key, falls[side])
        for side in (BID, ASK):
            t = traded[side]
            if t <= 0:
                continue
            c["trades"] += 1
            if changed[side]:
                c["changed"] += 1
                c["changed_exact"] += falls[side] == t
                continue
            c["unmatched"] += 1
            c["unmatched_units"] += t / self.unit
            if not self._open[side]:                             # the first trade since this side last changed
                c["early_asked"] += 1
                self._look_back(self._last[side], "early", key, t)
                if not changed[1 - side]:
                    self._look_back(self._last[1 - side], "early_control", key, t)
            self._open[side].append((key, t))
            self._control[1 - side].append((key, t))

    @staticmethod
    def _fall(side: int, before: Quote, after: Quote) -> float:
        """The units that left the old best queue; negative if it grew, 0 if a better price opened."""
        p0, v0, p1, v1 = (before[0], before[1], after[0], after[1]) if side == BID else \
                         (before[2], before[3], after[2], after[3])
        if p1 == p0:
            return v0 - v1
        return v0 if (p1 < p0) == (side == BID) else 0.0

    def _answer(self, waiting, name: str, key: int, fall: float, traded_now: float) -> None:
        """A side changed: how long the trades waiting for it had to wait, and whether it fell by them."""
        if not waiting:
            return
        total = sum(t for _, t in waiting)
        for trade_key, t in waiting:
            b = delay_bin(key - trade_key)
            self.delays[name][b] += 1
            self.delays[name + "_exact"][b] += fall in (t, total, total + traded_now)

    def _look_back(self, last, name: str, key: int, t: float) -> None:
        if last is not None:
            b = delay_bin(key - last[0])
            self.delays[name][b] += 1
            self.delays[name + "_exact"][b] += last[1] == t

    # The queues that emptied -------------------------------------------------------------------------

    def _start_emptied(self, key: int, side: int, before: Quote, traded_same: float) -> None:
        price, v = (before[0], before[1]) if side == BID else (before[2], before[3])
        within = np.zeros(len(WINDOWS))
        for trade_key, t in self._open[side]:
            within[delay_bin(key - trade_key):] += t
        self._emptied.append((key, side, price, v, traded_same, within))

    def _trades_after_emptying(self, key: int, after: Quote, trades) -> None:
        """Trades at the price of a queue that has emptied, until its window ends or the price is back."""
        still = []
        for queue in self._emptied:
            start, side, price, _, _, within = queue
            if key - start > WINDOWS[-1]:
                self._close(queue)
                continue
            t = sum(size for p, size in trades if p == price)
            if t > 0:
                within[delay_bin(key - start):] += t
            back = after[0] >= price or after[2] <= price        # a best price, of either side, is there again
            if back:
                self._close(queue)
            else:
                still.append(queue)
        self._emptied = still

    def _close(self, queue) -> None:
        _, _, _, v, same, within = queue
        b = v_bin(v / self.unit)
        self.emptied_units[b] += v / self.unit
        self.traded_same[b] += min(same, v) / self.unit
        self.traded_within[:, b] += np.minimum(same + within, v) / self.unit

    def summary(self) -> dict:
        """Plain sums. Call it after end_segment, which closes the last emptied queues."""
        return {"unit": self.unit, "windows_ns": WINDOWS.copy(), "counts": dict(self.counts),
                "delays": {k: v.copy() for k, v in self.delays.items()}, "emptied_units": self.emptied_units.copy(),
                "traded_same": self.traded_same.copy(), "traded_within": self.traded_within.copy()}


def matched_beyond_chance(summary: dict, name: str) -> np.ndarray:
    """Of the trades asked about (`late` or `early`), the number per delay bin whose units agree, less the
    number expected by chance from the opposite side at the same delay."""
    d = summary["delays"]
    n, control = d[name + "_control"], d[name + "_control_exact"]
    chance = np.divide(control, n, out=np.zeros(N_DELAYS), where=n > 0)
    return d[name + "_exact"] - d[name] * chance


def cancelled_part(summary: dict, v_min: float = 0.0) -> Tuple[float, np.ndarray]:
    """The part of the units in emptied queues of at least v_min that was cancelled: counting trades of
    the same timestamp only, and those within each window as well."""
    use = BIN_LOWER >= v_min
    units = summary["emptied_units"][use].sum()
    if units == 0:
        return float("nan"), np.full(len(WINDOWS), np.nan)
    return 1 - summary["traded_same"][use].sum() / units, 1 - summary["traded_within"][:, use].sum(axis=1) / units


def print_check(summary: dict) -> None:
    c, d = summary["counts"], summary["delays"]
    share = lambda a, b: f"{a / b:.1%}" if b else "-"
    print("\nlate-quote check: do trades and the quotes they cause share a timestamp?")
    print(f"  timestamps on a whole microsecond {share(c['keys_whole_us'], c['batches'])}, "
          f"on a whole millisecond {share(c['keys_whole_ms'], c['batches'])}")
    print(f"  trades at the best price (one per timestamp and side)          {c['trades']:>10,}")
    print(f"    that side's quote changed at the same timestamp              {share(c['changed'], c['trades']):>10}")
    print(f"      and the queue fell by exactly the units traded             {share(c['changed_exact'], c['changed']):>10}")
    print(f"    unmatched: that side did not change                          {share(c['unmatched'], c['trades']):>10}")
    asked = {"late": c["unmatched"], "early": c["early_asked"]}
    for name, title in (("late", "unmatched trades: time until that side next changed"),
                        ("early", "first unmatched trade after a change: time since that change")):
        print(f"\n  {title}\n    {'within':>12}{'trades':>12}{'units agree':>14}{'by chance':>12}"
              f"{'matched beyond chance, so far':>32}")
        so_far = np.cumsum(matched_beyond_chance(summary, name))
        for i, label in enumerate((*WINDOW_NAMES, "longer")):
            print(f"    {label:>12}{share(d[name][i], asked[name]):>12}{share(d[name + '_exact'][i], d[name][i]):>14}"
                  f"{share(d[name + '_control_exact'][i], d[name + '_control'][i]):>12}"
                  f"{share(so_far[i], asked[name]):>32}")
    print("\n  units in emptied queues that were cancelled, not traded")
    print(f"    {'trades counted':>32}{'all queues':>12}{'V below 8':>12}{'V 8 or more':>13}")
    rows = []
    for v_min in (0, 8):
        same, within = cancelled_part(summary, v_min)
        rows.append([same, *within])
    small = {**summary}
    use = BIN_LOWER < 8
    for k in ("emptied_units", "traded_same", "traded_within"):
        small[k] = summary[k] * use
    same, within = cancelled_part(small)
    rows.insert(1, [same, *within])
    for i, label in enumerate(("same timestamp only", *(f"and within {w}" for w in WINDOW_NAMES))):
        print(f"    {label:>32}{rows[0][i]:>12.1%}{rows[1][i]:>12.1%}{rows[2][i]:>13.1%}")


# The quote before each trade ---------------------------------------------------------------------------

QUOTE_VERSIONS = ("last row", "earlier timestamp", "late quotes moved")


def quotes_before_trades(key, is_quote, price, quotes, window: int = MATCH_WINDOW) -> dict:
    """The quote just before each trade, worked out in three ways, from the rows of one day in file order.

    key       timestamp of each row in nanoseconds, never falling
    is_quote  True for a quote row, False for a trade row
    price     the trade price (trade rows)
    quotes    one row per row: best bid, bid size, best ask, ask size (quote rows)

    Returns, per trade row, the four quote columns (NaN before the first quote):
        "last row"             the last quote row above the trade in the file (D37). A quote with the trade's
                               own timestamp may already show the trade's effect, and a late one is missing
        "earlier timestamp"    the last quote with an earlier timestamp: never shows the trade's own effect,
                               and all the fills of one order get the same quote, as in the model (D49)
        "late quotes moved"    the same, but the next change of a side, if it comes within `window` of a
                               trade at that side's best price that changed nothing at its own timestamp, is
                               taken to have happened straight after that trade (the last such trade, if
                               there are several). A change is not moved if its own timestamp has a trade at
                               the old price, which was then still there. If both best prices change at once,
                               both are moved."""
    key, is_quote, price = np.asarray(key, dtype=np.int64), np.asarray(is_quote, dtype=bool), np.asarray(price, dtype=float)
    quotes = np.asarray(quotes, dtype=float)
    n = len(key)
    with_nan = np.vstack([quotes, np.full(4, np.nan)])               # row -1: no quote yet
    last_quote = np.maximum.accumulate(np.where(is_quote, np.arange(n), -1))
    trade = ~is_quote
    out = {"last row": with_nan[last_quote[trade]]}

    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])         # the first row of each batch (timestamp)
    batch = np.repeat(np.arange(len(first)), np.diff(np.r_[first, n]))
    after = with_nan[last_quote[np.r_[first[1:] - 1, n - 1]]]        # the quote in force after each batch
    before = np.vstack([np.full(4, np.nan), after[:-1]])
    out["earlier timestamp"] = before[batch[trade]]

    stamps, order = key[first], np.arange(len(first))
    changes, moved_to, previous, hit_now = [], [], [], []
    for side in (0, 2):                                              # the bid's columns, then the ask's
        changed = np.any(after[:, side:side + 2] != before[:, side:side + 2], axis=1) & ~np.isnan(after[:, side])
        hit = np.zeros(len(first), dtype=bool)
        hit[batch[trade][price[trade] == before[batch[trade], side]]] = True
        k = np.flatnonzero(changed)
        waiting = np.maximum.accumulate(np.where(hit & ~changed, order, -1))[k]     # the last unmatched trade so far
        prev = np.r_[-1, k[:-1]] if len(k) else k
        late = (waiting > prev) & (stamps[k] - stamps[waiting] <= window) & ~hit[k]
        changes.append(k)
        moved_to.append(np.where(late, waiting, k))
        previous.append(prev)
        hit_now.append(hit[k])
    both, at_bid, at_ask = np.intersect1d(changes[0], changes[1], return_indices=True)
    both_prices = (after[both, 0] != before[both, 0]) & (after[both, 2] != before[both, 2])
    for i, j, k in zip(at_bid[both_prices], at_ask[both_prices], both[both_prices]):
        targets = [t for t in (moved_to[0][i], moved_to[1][j]) if t < k]
        if targets and not hit_now[0][i] and not hit_now[1][j] and max(previous[0][i], previous[1][j]) <= max(targets):
            moved_to[0][i] = moved_to[1][j] = max(targets)
    columns = []
    for side, k, position in zip((0, 2), changes, moved_to):
        at = np.searchsorted(position, batch[trade], side="left") - 1               # the last change before the batch
        columns.append(np.vstack([after[k, side:side + 2], np.full(2, np.nan)])[at])
    out["late quotes moved"] = np.hstack(columns)
    return out
