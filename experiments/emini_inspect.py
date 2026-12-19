"""
A survey of an E-mini data file (the format of experiments/emini.py), printing only summaries, never
rows of the data: the contracts and row types present, the date range and timestamp format, how often
each field is empty, the tick size, trade sizes, how often several trades share a timestamp (one large
order sweeping several prices), spreads and the depth at the best prices, how the rows spread over the
hours of the day, and how each trade sits against the quote in force before it. Its output settled how
the data is compared with the model (docs/decisions.md, D37).

For the trades in the days and hours that `stats` uses, a breakdown tests whether the quote in force is
really from before the trade: a quote with the trade's own timestamp may be the one the trade caused.
Each trade is split by whether it is the first trade at its timestamp (first fill) or not (later fill),
and by whether its last quote has the same timestamp or an earlier one. Its place against that quote
(below the bid, at the bid, inside, at the ask, above the ask) is counted. For trades whose last quote
has the same timestamp, the place and the side (buy above the mid, sell below) are also counted against
the last quote with an earlier timestamp.

    python -m experiments.emini inspect PATH_TO_CSV [--days 2010-05-05 2010-05-07] [--session 13:30 20:15]
"""

from __future__ import annotations

import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import emini
from experiments.emini import DAYS, NUMERIC, QUOTE_FIELDS, QUOTE_TIME, SESSION, quotes_in_force, read_chunks

POSITIONS = ("below bid", "at bid", "inside", "at ask", "above ask", "crossed", "no quote")
SIDES = ("buy", "sell", "at mid", "no quote")
FILLS = ("first fill", "later fill")
TIMINGS = ("quote earlier", "quote same time")


def position(price: np.ndarray, bid: np.ndarray, ask: np.ndarray) -> np.ndarray:
    """Where each trade price sits against a quote, as an index into POSITIONS. A quote with the ask at
    or below the bid is "crossed"; a missing bid or ask is "no quote"."""
    below_bid, above_ask = np.round(price - bid, 6), np.round(price - ask, 6)
    return np.select([~(np.isfinite(bid) & np.isfinite(ask)), np.round(ask - bid, 6) <= 0,
                      below_bid < 0, below_bid == 0, above_ask < 0, above_ask == 0],
                     [6, 5, 0, 1, 2, 3], default=4)


def side(price: np.ndarray, bid: np.ndarray, ask: np.ndarray) -> np.ndarray:
    """The side of each trade by a quote, as an index into SIDES: buy above the mid-price, sell below,
    unknown at the mid (the rule of analysis/stylised.py)."""
    from_mid = np.round(price - (bid + ask) / 2, 6)
    return np.select([~(np.isfinite(bid) & np.isfinite(ask)), from_mid > 0, from_mid < 0], [3, 0, 1], default=2)


def quotes_before_timestamp(chunk: pd.DataFrame, filled: pd.DataFrame, carried: dict) -> pd.DataFrame:
    """For every row, the quote of its contract in force at the end of the last timestamp before the
    row's own: quotes with the row's own timestamp are left out. filled is quotes_in_force for the chunk.

    carried holds, per contract, (the quote in force before the last timestamp seen, the quote in force
    at the end, that timestamp); it is updated here, so a timestamp that spans two chunks is handled."""
    out = pd.DataFrame(np.nan, index=chunk.index, columns=QUOTE_FIELDS)
    stamps = chunk["Date-Time"].astype("string").fillna("").to_numpy(dtype=object)
    values = filled[QUOTE_FIELDS].to_numpy(dtype=float)
    nothing = np.full(len(QUOTE_FIELDS), np.nan)
    for ric, rows in chunk.groupby("#RIC", sort=False).indices.items():
        before, end, last_stamp = carried.get(ric, (nothing, nothing, "\0none"))
        # Two rows in front: the carried quote before the last timestamp, and the carried quote at its end.
        s = np.concatenate([["\0before", last_stamp], stamps[rows]])
        v = np.vstack([before, end, values[rows]])
        new_stamp = np.ones(len(s), dtype=bool)
        new_stamp[1:] = s[1:] != s[:-1]
        first_of_stamp = np.maximum.accumulate(np.where(new_stamp, np.arange(len(s)), 0))
        out.iloc[rows] = v[first_of_stamp[2:] - 1]
        carried[ric] = (v[first_of_stamp[-1] - 1], v[-1], s[-1])
    return out


def timestamp_pattern(text: str) -> str:
    """The shape of a timestamp with every digit replaced, e.g. '2026-09-01T13:30:00.123Z' ->
    'dddd-dd-ddTdd:dd:dd.dddZ', so the format can be reported without the values."""
    return re.sub(r"\d", "d", text)


class Summary:
    """Running totals over the chunks of the file. days and session choose the trades of the breakdown."""

    def __init__(self, days=DAYS, session=SESSION):
        self.days_used, self.session = tuple(days), tuple(session)
        self.rows = 0
        self.by_ric = Counter()
        self.by_type = Counter()
        self.by_ric_type = Counter()
        self.domains = Counter()
        self.patterns = Counter()
        self.empty = {kind: Counter() for kind in ("Trade", "Quote")}
        self.typed_rows = Counter()
        self.first, self.last = None, None
        self.out_of_order = 0
        self.last_time = None                # the last valid timestamp of the chunk before
        self.days = Counter()
        self.hours = Counter()
        self.prices = set()
        self.volumes = []
        self.same_time_trades = 0
        self.trade_steps = Counter()
        self.spreads = Counter()
        self.crossed = 0
        self.bid_sizes, self.ask_sizes = [], []
        self.last_trade = {}        # per contract: (timestamp text, price) of the last trade seen
        self.carried_quotes = {}    # per contract: the quote in force at the end of the chunks so far
        self.priced_trades = 0            # trade rows with a price
        self.trades_no_quote = 0          # trades before any quote of their contract
        self.trades_quote_same_time = 0   # trades whose quote in force has the trade's own timestamp
        self.trades_outside_quote = 0     # trades priced below the bid or above the ask in force
        self.carried_earlier = {}         # per contract: see quotes_before_timestamp
        self.session_trades = 0                  # trades in the breakdown
        self.by_last_quote = Counter()           # (fill, timing, position against the last quote)
        self.by_earlier_quote = Counter()        # same-time trades: (fill, position against the earlier quote)
        self.sides = Counter()                   # same-time trades: (fill, side by last quote, side by earlier)

    def add(self, chunk: pd.DataFrame) -> None:
        self.rows += len(chunk)
        self.by_ric.update(chunk["#RIC"])
        self.by_type.update(chunk["Type"].fillna("(empty)"))
        self.by_ric_type.update(zip(chunk["#RIC"], chunk["Type"].fillna("(empty)")))
        self.domains.update(chunk["Domain"].fillna("(empty)"))
        stamps = chunk["Date-Time"].dropna().astype(str)
        self.patterns.update(timestamp_pattern(s) for s in stamps.iloc[:: max(1, len(stamps) // 1000)])

        times = pd.to_datetime(chunk["Date-Time"], format="ISO8601", utc=True, errors="coerce")
        valid = times.dropna()
        if len(valid):
            self.first = valid.min() if self.first is None else min(self.first, valid.min())
            self.last = valid.max() if self.last is None else max(self.last, valid.max())
            self.out_of_order += int((valid.diff().dt.total_seconds() < 0).sum())
            if self.last_time is not None and valid.iloc[0] < self.last_time:
                self.out_of_order += 1           # where this chunk meets the one before
            self.last_time = valid.iloc[-1]
            self.days.update(valid.dt.strftime("%Y-%m-%d"))
            self.hours.update(valid.dt.hour)

        for kind in ("Trade", "Quote"):
            rows = chunk[chunk["Type"] == kind]
            self.typed_rows[kind] += len(rows)
            for column in NUMERIC:
                self.empty[kind][column] += int(rows[column].isna().sum())

        trades = chunk[chunk["Type"] == "Trade"].dropna(subset=["Price"])
        self.prices.update(np.round(trades["Price"].to_numpy(), 6))
        self.volumes.append(trades["Volume"].dropna().to_numpy())
        first_fill = pd.Series(True, index=trades.index)     # the first trade of its contract at its timestamp
        for ric, group in trades.groupby("#RIC", sort=False):
            stamp, price = group["Date-Time"].astype(str).to_numpy(), group["Price"].to_numpy()
            previous = self.last_trade.get(ric)
            if previous is not None:
                stamp, price = np.concatenate([[previous[0]], stamp]), np.concatenate([[previous[1]], price])
            new = stamp[1:] != stamp[:-1]
            first_fill[group.index] = new if previous is not None else np.concatenate([[True], new])
            self.same_time_trades += int((~new).sum())
            self.trade_steps.update(np.round(np.abs(np.diff(price)), 6))
            self.last_trade[ric] = (stamp[-1], price[-1])

        # How each trade sits against the quote in force before it. A quote with the trade's own
        # timestamp may have been caused by the trade (rows of one timestamp may be in any order), and a
        # trade priced outside the quote means the quote is stale or out of order.
        filled = quotes_in_force(chunk, self.carried_quotes)
        earlier = quotes_before_timestamp(chunk, filled, self.carried_earlier).loc[trades.index]
        q = filled.loc[trades.index]
        bid, ask, price = q["Bid Price"].to_numpy(), q["Ask Price"].to_numpy(), trades["Price"].to_numpy()
        known = np.isfinite(bid) & np.isfinite(ask)
        self.priced_trades += len(trades)
        self.trades_no_quote += int((~known).sum())
        same_time = q[QUOTE_TIME].astype("string").eq(trades["Date-Time"].astype("string")).fillna(False)
        self.trades_quote_same_time += int(same_time.sum())
        self.trades_outside_quote += int((known & ((np.round(price - bid, 6) < 0) | (np.round(price - ask, 6) > 0))).sum())

        # The breakdown, for the trades in the days and hours that stats uses.
        trade_times = times.loc[trades.index]
        clock = trade_times.dt.strftime("%H:%M")
        used = (trade_times.dt.strftime("%Y-%m-%d").isin(self.days_used)
                & (clock >= self.session[0]) & (clock < self.session[1])).to_numpy()
        fill = np.where(first_fill.to_numpy(), 0, 1)[used]
        timing = same_time.to_numpy(dtype=bool)[used].astype(int)
        p, b, a = price[used], bid[used], ask[used]
        eb, ea = earlier["Bid Price"].to_numpy()[used], earlier["Ask Price"].to_numpy()[used]
        self.session_trades += int(used.sum())
        self.by_last_quote.update(zip(fill, timing, position(p, b, a)))
        st = timing == 1
        self.by_earlier_quote.update(zip(fill[st], position(p[st], eb[st], ea[st])))
        self.sides.update(zip(fill[st], side(p[st], b[st], a[st]), side(p[st], eb[st], ea[st])))

        quotes = chunk[chunk["Type"] == "Quote"].dropna(subset=["Bid Price", "Ask Price"])
        self.prices.update(np.round(quotes["Bid Price"].to_numpy(), 6))
        self.prices.update(np.round(quotes["Ask Price"].to_numpy(), 6))
        spread = np.round((quotes["Ask Price"] - quotes["Bid Price"]).to_numpy(), 6)
        self.spreads.update(spread)
        self.crossed += int((spread <= 0).sum())
        self.bid_sizes.append(quotes["Bid Size"].dropna().to_numpy())
        self.ask_sizes.append(quotes["Ask Size"].dropna().to_numpy())

    def tick(self) -> float:
        """The smallest gap between two prices that occur: the tick size."""
        prices = np.sort(np.fromiter(self.prices, float))
        gaps = np.round(np.diff(prices), 6)
        gaps = gaps[gaps > 0]
        return float(gaps.min()) if len(gaps) else float("nan")


def share(part: int, whole: int) -> str:
    return f"{part / whole:.1%}" if whole else "-"


def quantiles(values: np.ndarray, label: str) -> str:
    if len(values) == 0:
        return f"{label}: none"
    q = np.percentile(values, [50, 90, 99])
    return (f"{label}: median {q[0]:g}, 90% below {q[1]:g}, 99% below {q[2]:g}, largest {values.max():g}, "
            f"mean {values.mean():.2f}")


def report(s: Summary, seconds: float) -> None:
    print(f"\n{s.rows:,} rows read in {seconds:.0f}s\n")
    print("Contracts (#RIC) and row types:")
    for ric, n in s.by_ric.most_common():
        types = ", ".join(f"{kind} {s.by_ric_type[(ric, kind)]:,}" for kind in s.by_type if s.by_ric_type[(ric, kind)])
        print(f"  {ric:12} {n:>12,} rows ({share(n, s.rows)})   {types}")
    print("Row types: " + ", ".join(f"{kind} {n:,} ({share(n, s.rows)})" for kind, n in s.by_type.most_common()))
    print("Domain: " + ", ".join(f"{d} {n:,}" for d, n in s.domains.most_common()))

    print("\nTimestamps:")
    sampled = sum(s.patterns.values())
    for pattern, n in s.patterns.most_common(3):
        digits = len(re.match(r"d*", pattern.split(".", 1)[1]).group()) if "." in pattern else 0
        print(f"  format {pattern}   ({digits} digits after the seconds; {share(n, sampled)} of rows sampled)")
    if s.first is not None:
        print(f"  from {s.first} to {s.last} (UTC), {len(s.days)} calendar days with data, "
              f"median {int(np.median(list(s.days.values()))):,} rows per day")
    print(f"  rows earlier than the row before: {s.out_of_order:,}")
    print("  rows per hour of the day (UTC): " + ", ".join(f"{h:02d}h {share(s.hours[h], s.rows)}" for h in range(24)))

    print("\nEmpty fields (share of the rows of that type):")
    for kind in ("Trade", "Quote"):
        n = s.typed_rows[kind]
        print(f"  {kind:5} rows: " + ", ".join(f"{c} {share(s.empty[kind][c], n)}" for c in NUMERIC))

    tick = s.tick()
    print(f"\nTick size (smallest gap between prices that occur): {tick:g}")
    volumes = np.concatenate(s.volumes) if s.volumes else np.empty(0)
    print("Trades:")
    print("  " + quantiles(volumes, "size (contracts)"))
    print(f"  trades with the same timestamp as the trade before (same contract): {s.same_time_trades:,} "
          f"({share(s.same_time_trades, len(volumes))})")
    steps = sum(s.trade_steps.values())
    if steps and np.isfinite(tick):
        moves = Counter()
        for gap, n in s.trade_steps.items():
            moves[min(int(round(gap / tick)), 4)] += n
        print("  price change from one trade to the next: " + ", ".join(
            f"{'4+' if k == 4 else k} tick{'s' if k != 1 else ''} {share(moves[k], steps)}" for k in range(5)))
    n_trades = s.priced_trades
    print(f"  trades before any quote of their contract: {s.trades_no_quote:,} ({share(s.trades_no_quote, n_trades)})")
    print(f"  trades whose last quote has the same timestamp: {s.trades_quote_same_time:,} "
          f"({share(s.trades_quote_same_time, n_trades)})")
    print(f"  trades priced outside the bid and ask of the last quote: {s.trades_outside_quote:,} "
          f"({share(s.trades_outside_quote, n_trades)})")
    n_quotes = sum(s.spreads.values())
    print("Quotes:")
    if n_quotes and np.isfinite(tick):
        ticks = Counter()
        for gap, n in s.spreads.items():
            ticks[min(max(int(round(gap / tick)), 0), 4)] += n
        print("  spread: " + ", ".join(f"{'4+' if k == 4 else k} tick{'s' if k != 1 else ''} {share(ticks[k], n_quotes)}"
                                       for k in range(5)))
    print(f"  crossed or locked quotes (ask at or below bid): {s.crossed:,} ({share(s.crossed, n_quotes)})")
    for name, sizes in (("bid", s.bid_sizes), ("ask", s.ask_sizes)):
        print("  " + quantiles(np.concatenate(sizes) if sizes else np.empty(0), f"{name} size at the best price (contracts)"))
    others = {k: n for k, n in s.by_type.items() if k not in ("Trade", "Quote")}
    if others:
        print("\nOther row types (ignored by later analysis unless decided otherwise): "
              + ", ".join(f"{k} {n:,}" for k, n in others.items()))
    report_breakdown(s)


def report_breakdown(s: Summary) -> None:
    print(f"\nTrades from {s.session[0]} to {s.session[1]} UTC on {', '.join(s.days_used)}: {s.session_trades:,}")
    if not s.session_trades:
        return
    print("  (first fill: the first trade of its contract at its timestamp; later fill: a trade with the same\n"
          "  timestamp as the trade before it. Each row gives its trades, then shares of that row.)")
    width = 28

    def table(title, rows):
        print(f"\n  {title}")
        print("  " + " " * width + f"{'trades':>11}" + "".join(f"{name:>11}" for name in POSITIONS))
        for label, counts in rows:
            total = sum(counts)
            print(f"  {label:{width}}{total:>11,}" + "".join(f"{share(n, total):>11}" for n in counts))

    table("Place against the last quote before the trade:",
          [(f"{FILLS[f]}, {TIMINGS[t]}", [s.by_last_quote[(f, t, k)] for k in range(len(POSITIONS))])
           for f in range(2) for t in range(2)])
    table("Trades whose last quote has the same timestamp, placed against the last quote with an earlier timestamp:",
          [(FILLS[f], [s.by_earlier_quote[(f, k)] for k in range(len(POSITIONS))]) for f in range(2)])
    print("\n  The same trades: side by the last quote (rows) and by the last quote with an earlier timestamp (columns):")
    for f in range(2):
        print(f"    {FILLS[f]:{width - 2}}" + "".join(f"{name:>11}" for name in SIDES))
        for i, name in enumerate(SIDES):
            print(f"      {name:{width - 4}}" + "".join(f"{s.sides[(f, i, j)]:>11,}" for j in range(len(SIDES))))


def inspect(path: Path, max_rows: int | None = None, days=DAYS, session=SESSION) -> Summary:
    start = time.perf_counter()
    summary = Summary(days, session)
    for count, chunk in enumerate(read_chunks(path, max_rows), 1):
        summary.add(chunk)
        print(f"  {count * emini.CHUNK:,} rows read..." if len(chunk) == emini.CHUNK else "", end="\r" if len(chunk) == emini.CHUNK else "",
              flush=True)
    report(summary, time.perf_counter() - start)
    return summary

