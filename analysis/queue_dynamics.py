"""
The dynamics of the queues at the best prices (docs/queue_dynamics/decisions.md, D50), from rows of
trades and best quotes, the same way for the E-mini and the model.

Rows are fed in time order to a RowBatcher. All rows with one timestamp make one batch, so the order of
the rows within a timestamp does not matter. For each batch and each side, with V the units at that
side's best price in the last quote before the batch and V' those in the batch's last quote:

    best price unchanged   dV = V' - V;  T = units traded at that price in the batch;
                           N = dV + T: net new limit orders (N > 0) or net cancellations (N < 0)
    queue emptied          the best price moved away (bid down, ask up): the old queue went from V to
                           0, so dV = -V, T = units traded at the old price, N = dV + T (the part of
                           the queue cancelled rather than traded)
    better price opened    the best price moved inside the spread (bid up, ask down): the old queue is
                           no longer the best, and dV, T and N are not defined

V, dV, T and N are divided by `unit`, the median trade size (2 contracts in the E-mini, 1 unit in the
model). QueueMeter adds everything up in plain sums, so the sums of several runs or days can be added
(combine) and the measures worked out at the end (measures):

    pi_M, pi_L, pi_C   of the batches that touch a queue of size V (best price unchanged, or the queue
                       emptied): the share with a market order at that price (T > 0), with net limit
                       orders (N > 0), with net cancellations (N < 0); and pi_E, the share in which the
                       queue emptied
    F, D               F(V) = <dV | V> and D(V) = 1/2 <dV^2 | V> per batch that touches the queue at an
                       unchanged best price (as Garèche et al., who treat price moves apart), with F
                       split into <N | V> and -<T | V>
    per trade          batches touching a best queue, and the units added (net limit orders), cancelled
                       (net cancellations) and traded at the best queues, per trade
    price moves        how big the queue was before it emptied, how big the new best queue is, how
                       often an emptied queue's price comes back next (refilled), and the chance that
                       the next mid-price move is up given the imbalance (V_bid - V_ask)/(V_bid + V_ask)
                       at the start of each batch

V is grouped in bins that double: [0, 1), [1, 2), [2, 4), ..., [2^12, 2^13), and 2^13 or more.
A batch whose quote before or after is locked or crossed (ask at or below bid) or incomplete, or which
has a trade without a size, is left out (and counted).
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

N_BINS = 15                                      # [0, 1), [1, 2), [2, 4), ..., [2^12, 2^13), [2^13, inf)
BIN_LOWER = np.concatenate(([0.0], 2.0 ** np.arange(N_BINS - 1)))
IMBALANCE_EDGES = np.linspace(-1.0, 1.0, 11)     # 10 bins of the imbalance
BID, ASK = 0, 1

# A quote: (best bid, units at the best bid, best ask, units at the best ask); prices in ticks.
Quote = Tuple[float, float, float, float]

# Per bin of V: for the shares (batches that touch the queue, emptied ones included) and for the flows
# per trade; then, for F and D, the batches at an unchanged best price only.
BIN_SUMS = ("touched", "market", "limit", "cancel", "market_and_limit", "market_and_cancel", "emptied",
            "sum_added", "sum_cancelled", "sum_traded",
            "same", "sum_v", "sum_dv", "sum_dv2", "sum_n", "sum_t")
MOVE_HISTS = ("emptied_from", "after_emptied", "after_improved")
SCALARS = ("batches", "batches_touching", "quote_changes", "trades", "trade_units", "trade_batches",
           "trades_off_best", "mid_moves", "emptied", "improved", "refilled", "stepped_on",
           "skipped_quote", "skipped_size")


def v_bin(v: float) -> int:
    """The bin of a queue size (in units of the median trade size)."""
    if v < 1:
        return 0
    return min(int(math.floor(math.log2(v))) + 1, N_BINS - 1)


def imbalance_bin(v_bid: float, v_ask: float) -> Optional[int]:
    total = v_bid + v_ask
    if total <= 0:
        return None
    i = (v_bid - v_ask) / total
    return min(int((i + 1.0) / 2.0 * (len(IMBALANCE_EDGES) - 1)), len(IMBALANCE_EDGES) - 2)


def valid(q: Optional[Quote]) -> bool:
    return (q is not None and not any(math.isnan(x) for x in q) and q[2] > q[0])


class QueueMeter:
    """Adds up the queue dynamics of batches (see the module docstring). keep_log keeps, for every
    batch that touches a queue at an unchanged best price, (batch key, side, dV, T, N) in raw units,
    for checking against known events."""

    def __init__(self, unit: float = 1.0, keep_log: bool = False):
        self.unit = float(unit)
        self.bins = {name: np.zeros(N_BINS) for name in BIN_SUMS}
        self.moves = {name: np.zeros(N_BINS) for name in MOVE_HISTS}
        self.up = np.zeros(len(IMBALANCE_EDGES) - 1)
        self.down = np.zeros(len(IMBALANCE_EDGES) - 1)
        self.scalars = {name: 0 for name in SCALARS}
        self._pending = np.zeros(len(IMBALANCE_EDGES) - 1)
        self._emptied_at: List[Optional[float]] = [None, None]   # per side: the price its queue emptied at
        self.keep_log = keep_log
        self.log: List[tuple] = []

    def end_segment(self) -> None:
        """A gap in the data (a new day): nothing carries over to the next batch."""
        self._pending[:] = 0
        self._emptied_at = [None, None]

    def add_batch(self, key, before: Quote, after: Quote, trades: Sequence[Tuple[float, float]],
                  bad_size: bool = False) -> None:
        s = self.scalars
        if bad_size:
            s["skipped_size"] += 1
            return
        if not (valid(before) and valid(after)):
            s["skipped_quote"] += 1
            self.end_segment()
            return
        unit = self.unit
        s["batches"] += 1
        s["trades"] += len(trades)
        if trades:
            s["trade_batches"] += 1
        bid0, vb0, ask0, va0 = before
        bid1, vb1, ask1, va1 = after
        t_side = [0.0, 0.0]
        for price, size in trades:
            s["trade_units"] += size
            if price == bid0:
                t_side[BID] += size
            elif price == ask0:
                t_side[ASK] += size
            else:
                s["trades_off_best"] += 1
        if after != before:
            s["quote_changes"] += 1
        ib = imbalance_bin(vb0, va0)
        if ib is not None:
            self._pending[ib] += 1
        touching = False
        for side, p0, v0, p1, v1 in ((BID, bid0, vb0, bid1, vb1), (ASK, ask0, va0, ask1, va1)):
            t = t_side[side] / unit
            if p1 == p0:
                dv = (v1 - v0) / unit
                if dv == 0 and t == 0:
                    continue
                touching = True
                self._count(v0 / unit, dv, t, emptied=False)
                if self.keep_log:
                    self.log.append((key, side, v1 - v0, t_side[side], v1 - v0 + t_side[side]))
                continue
            touching = True
            emptied = p1 < p0 if side == BID else p1 > p0
            if self._emptied_at[side] is not None:          # the change after a queue emptied
                s["refilled" if p1 == self._emptied_at[side] else "stepped_on"] += 1
                self._emptied_at[side] = None
            if emptied:
                s["emptied"] += 1
                self._count(v0 / unit, -v0 / unit, t, emptied=True)
                self.moves["emptied_from"][v_bin(v0 / unit)] += 1
                self.moves["after_emptied"][v_bin(v1 / unit)] += 1
                self._emptied_at[side] = p0
            else:
                s["improved"] += 1
                self.moves["after_improved"][v_bin(v1 / unit)] += 1
        if touching:
            s["batches_touching"] += 1
        mid0, mid1 = bid0 + ask0, bid1 + ask1                # twice the mid-prices
        if mid1 != mid0:
            s["mid_moves"] += 1
            (self.up if mid1 > mid0 else self.down)[:] += self._pending
            self._pending[:] = 0

    def _count(self, v: float, dv: float, t: float, emptied: bool) -> None:
        """One batch touching a queue of size v (all in units of the median trade size)."""
        n = dv + t
        b = v_bin(v)
        bins = self.bins
        bins["touched"][b] += 1
        bins["market"][b] += t > 0
        bins["limit"][b] += n > 0
        bins["cancel"][b] += n < 0
        bins["market_and_limit"][b] += t > 0 and n > 0
        bins["market_and_cancel"][b] += t > 0 and n < 0
        bins["emptied"][b] += emptied
        bins["sum_added"][b] += max(n, 0.0)
        bins["sum_cancelled"][b] += max(-n, 0.0)
        bins["sum_traded"][b] += t
        if not emptied:
            bins["same"][b] += 1
            bins["sum_v"][b] += v
            bins["sum_dv"][b] += dv
            bins["sum_dv2"][b] += dv * dv
            bins["sum_n"][b] += n
            bins["sum_t"][b] += t

    def summary(self) -> dict:
        """Plain sums (numbers and arrays), which can be added over runs or days with combine."""
        return {"unit": self.unit, "bins": {k: v.copy() for k, v in self.bins.items()},
                "moves": {k: v.copy() for k, v in self.moves.items()}, "up": self.up.copy(),
                "down": self.down.copy(), "scalars": dict(self.scalars)}


class RowBatcher:
    """Turns rows of trades and quotes, in time order, into batches (one per timestamp) for one or more
    meters (QueueMeter; LateQuoteCheck and LateQuoteMatcher in analysis/late_quotes.py). Rows of one timestamp may come in any order. The quote before a batch is the last quote
    of the batches before it; a batch with no quote row keeps that quote."""

    def __init__(self, *meters):
        self.meters = meters
        self.state: Optional[Quote] = None      # the quote in force before the current batch
        self.key = None
        self.after: Optional[Quote] = None
        self.trades: List[Tuple[float, float]] = []
        self.bad_size = False

    def set_state(self, quote: Quote) -> None:
        """Start from a known quote (the model, when measuring starts)."""
        self.flush()
        self.state = quote

    def quote(self, key, quote: Quote) -> None:
        self._at(key)
        self.after = quote

    def trade(self, key, price: float, size: float) -> None:
        self._at(key)
        if size != size:                        # NaN: a trade without a size
            self.bad_size = True
        else:
            self.trades.append((price, size))

    def _at(self, key) -> None:
        if key != self.key:
            self.flush()
            self.key = key

    def flush(self) -> None:
        """Hand the current batch to the meters."""
        if self.key is None:
            return
        after = self.after if self.after is not None else self.state
        if self.state is not None and after is not None:
            for meter in self.meters:
                meter.add_batch(self.key, self.state, after, self.trades, self.bad_size)
        self.state = after
        self.key, self.after, self.trades, self.bad_size = None, None, [], False

    def end_segment(self) -> None:
        """A gap in the data (a new day): the next batch has no quote before it."""
        self.flush()
        self.state = None
        for meter in self.meters:
            meter.end_segment()


def combine(summaries: Iterable[dict]) -> dict:
    """The sum of several summaries (runs, days). They must have the same unit."""
    summaries = list(summaries)
    first = summaries[0]
    if any(s["unit"] != first["unit"] for s in summaries):
        raise ValueError("summaries with different units cannot be added")
    return {"unit": first["unit"],
            "bins": {k: sum(s["bins"][k] for s in summaries) for k in first["bins"]},
            "moves": {k: sum(s["moves"][k] for s in summaries) for k in first["moves"]},
            "up": sum(s["up"] for s in summaries), "down": sum(s["down"] for s in summaries),
            "scalars": {k: sum(s["scalars"][k] for s in summaries) for k in first["scalars"]}}


def _ratio(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.full_like(a, np.nan), where=b > 0)


def measures(summary: dict, min_batches: int = 50) -> dict:
    """The measures of D50 from a summary. Bins with fewer than min_batches batches are NaN."""
    b, s, m = summary["bins"], summary["scalars"], summary["moves"]
    n = np.where(b["touched"] >= min_batches, b["touched"], 0)
    same = np.where(b["same"] >= min_batches, b["same"], 0)
    trades = s["trades"]
    emptied_next = s["refilled"] + s["stepped_on"]
    # the units traded and cancelled (net) in the batches that emptied a queue: all batches less the others
    emptied_traded = float((b["sum_traded"] - b["sum_t"]).sum())
    emptied_cancelled = float((b["sum_cancelled"] - b["sum_added"] + b["sum_n"]).sum())
    return {
        "unit": summary["unit"],
        "v_lower": BIN_LOWER, "v_mean": _ratio(b["sum_v"], same), "touched": b["touched"], "same": b["same"],
        "pi_M": _ratio(b["market"], n), "pi_L": _ratio(b["limit"], n), "pi_C": _ratio(b["cancel"], n),
        "pi_ML": _ratio(b["market_and_limit"], n), "pi_MC": _ratio(b["market_and_cancel"], n),
        "pi_E": _ratio(b["emptied"], n),
        "F": _ratio(b["sum_dv"], same), "F_N": _ratio(b["sum_n"], same), "F_T": -_ratio(b["sum_t"], same),
        "D": 0.5 * _ratio(b["sum_dv2"], same),
        "batches_per_trade": s["batches_touching"] / trades if trades else float("nan"),
        "quote_changes_per_trade": s["quote_changes"] / trades if trades else float("nan"),
        "trades_per_market_order": trades / s["trade_batches"] if s["trade_batches"] else float("nan"),
        "added_per_trade": float(b["sum_added"].sum()) / trades if trades else float("nan"),
        "cancelled_per_trade": float(b["sum_cancelled"].sum()) / trades if trades else float("nan"),
        "traded_at_best_per_trade": float(b["sum_traded"].sum()) / trades if trades else float("nan"),
        "mid_moves_per_trade": s["mid_moves"] / trades if trades else float("nan"),
        "share_trades_off_best": s["trades_off_best"] / trades if trades else float("nan"),
        "emptied_from": m["emptied_from"], "after_emptied": m["after_emptied"], "after_improved": m["after_improved"],
        "share_emptied": s["emptied"] / (s["emptied"] + s["improved"]) if s["emptied"] + s["improved"] else float("nan"),
        "emptied_cancelled": emptied_cancelled / (emptied_traded + emptied_cancelled) if s["emptied"] else float("nan"),
        "refilled": s["refilled"] / emptied_next if emptied_next else float("nan"),
        "imbalance_mid": (IMBALANCE_EDGES[:-1] + IMBALANCE_EDGES[1:]) / 2,
        "p_up": _ratio(summary["up"], summary["up"] + summary["down"]),
        "scalars": dict(s),
    }
