"""
E-mini S&P 500 futures data (Refinitiv / LSEG Tick History "Time and Sales" format), for comparing the
model with a real market. The data stays outside the repository: every command takes the file's path
as an argument, and prints or saves only summaries, never rows of the data.

Expected columns:

    #RIC        contract code, e.g. ESZ6 (December 2026)
    Domain      e.g. Market Price
    Date-Time   timestamp, ISO 8601
    Type        Trade or Quote (others are counted and otherwise ignored)
    Price, Volume                                   filled on Trade rows
    Bid Price, Bid Size, Ask Price, Ask Size        filled on Quote rows: the best price on each side

    python -m experiments.emini inspect PATH_TO_CSV [--days ...] [--session FROM TO]
    python -m experiments.emini stats PATH_TO_CSV [--ric ESc1]
    python -m experiments.emini late-quotes PATH_TO_CSV [--ric ESc1]

`stats` computes the statistics of analysis/stylised.py in trade time, the same ones as for the model
(experiments/emini_compare.py), from regular trading hours (13:30-20:15 UTC) on the days given
(default 5 and 7 May 2010, leaving out the flash crash of 6 May). Each day is one segment. For every
trade the mid-price, spread and sizes at the best prices are those of the last quote with an earlier
timestamp: a quote with the trade's own timestamp may already show its effect (D50), and in the model
too every fill of an order has the quote from before the order (D49).
Prices are converted to ticks of 0.25. Only the statistics are saved (results/emini/emini_stats.pkl).
The file must hold one contract only, or --ric must name the one to use: quotes of one contract are
never attached to trades of another.

`inspect` (experiments/emini_inspect.py) reads the whole file and prints only summaries; its output
settled how the data is compared with the model (docs/decisions.md, D37). --days and --session choose
the trades of its breakdown against the quote in force (same defaults as stats).

`late-quotes` (experiments/emini_late_quotes.py) computes the statistics of `stats` with the quote before
each trade worked out in three ways, to see whether quotes that arrive late change them (D50).

The file is read in two stages, which other measurements of the data can reuse:
    read_chunks       the file in chunks of CHUNK rows, number columns converted
    quotes_in_force   for every row, the last quote of its contract at or before it
    quotes_before_timestamp   for every row, the last quote of its contract with an earlier timestamp
"""

from __future__ import annotations

import argparse
import pickle
import time
from pathlib import Path
from typing import Dict, Iterator, Optional

import numpy as np
import pandas as pd

from analysis.stylised import stylised_facts, summary_rows

TICK = 0.25                                  # E-mini S&P 500 tick size, in index points (found by inspect)
DAYS = ("2010-05-05", "2010-05-07")
SESSION = ("13:30", "20:15")                 # regular trading hours in UTC (08:30-15:15 Chicago, in May)
STATS_OUT = Path("results/emini/emini_stats.pkl")
COLUMNS = ["#RIC", "Domain", "Date-Time", "Type", "Price", "Volume", "Bid Price", "Bid Size", "Ask Price", "Ask Size"]
NUMERIC = ["Price", "Volume", "Bid Price", "Bid Size", "Ask Price", "Ask Size"]
QUOTE_FIELDS = ["Bid Price", "Bid Size", "Ask Price", "Ask Size"]
QUOTE_TIME = "Quote Time"                    # added by quotes_in_force: the Date-Time of the quote row
CHUNK = 1_000_000
NO_RIC = "(empty)"                           # contract name given to rows with an empty #RIC


def read_chunks(path: Path, max_rows: Optional[int] = None) -> Iterator[pd.DataFrame]:
    """The file in chunks of CHUNK rows (the first max_rows rows only, if given), with the number
    columns converted (an unreadable value becomes NaN) and an empty #RIC replaced by NO_RIC."""
    reader = pd.read_csv(path, usecols=lambda c: c in COLUMNS, chunksize=CHUNK, nrows=max_rows,
                         dtype={"#RIC": "string", "Domain": "string", "Date-Time": "string", "Type": "string"})
    for chunk in reader:
        missing = [c for c in COLUMNS if c not in chunk.columns]
        if missing:
            raise SystemExit(f"Columns not found: {missing}. This script expects: {COLUMNS}")
        for column in NUMERIC:
            chunk[column] = pd.to_numeric(chunk[column], errors="coerce")
        chunk["#RIC"] = chunk["#RIC"].fillna(NO_RIC)
        yield chunk


def quotes_in_force(chunk: pd.DataFrame, carried: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """For every row of the chunk, the quote in force: the last quote row of the same contract at or
    before it, field by field (a quote row that fills only some fields changes only those), with that
    quote row's Date-Time in QUOTE_TIME. A trade row's own quote fields are empty, so it gets the quote
    before it. Rows before their contract's first quote get NaN.

    carried holds, per contract, the quote in force at the end of the chunks read so far; it is updated
    here, so the quote is carried from one chunk to the next."""
    is_quote = chunk["Type"] == "Quote"
    quotes = chunk[QUOTE_FIELDS].where(is_quote)
    quotes[QUOTE_TIME] = chunk["Date-Time"].where(is_quote)
    parts = []
    for ric, rows in quotes.groupby(chunk["#RIC"], sort=False):
        before = carried.get(ric, pd.DataFrame([[np.nan] * 4 + [pd.NA]], columns=QUOTE_FIELDS + [QUOTE_TIME]))
        filled = pd.concat([before, rows]).ffill().iloc[1:]
        filled.index = rows.index
        if is_quote[rows.index].any():
            carried[ric] = filled[is_quote[rows.index]].iloc[[-1]].reset_index(drop=True)
        parts.append(filled)
    return pd.concat(parts).loc[chunk.index]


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


def trade_segments(path: Path, days=DAYS, session=SESSION, max_rows: Optional[int] = None,
                   ric: Optional[str] = None) -> list:
    """One segment per day (analysis/stylised.py): every trade in the session, with the last
    quote that has an earlier timestamp (D50). ric names the contract to use; None means the file must hold one contract only, and
    reading stops with an error if a second one appears."""
    parts = {day: [] for day in days}
    carried: Dict[str, pd.DataFrame] = {}
    carried_earlier: dict = {}
    contracts = set()
    for chunk in read_chunks(path, max_rows):
        if ric is None:
            contracts.update(chunk["#RIC"].unique())
            if len(contracts) > 1:
                raise SystemExit(f"The file holds more than one contract ({', '.join(sorted(contracts))}); "
                                 f"choose one with --ric.")
        else:
            chunk = chunk[chunk["#RIC"] == ric]
            if chunk.empty:
                continue
        earlier = quotes_before_timestamp(chunk, quotes_in_force(chunk, carried), carried_earlier)
        trades = (chunk["Type"] == "Trade") & chunk["Price"].notna()
        if not trades.any():
            continue
        times = pd.to_datetime(chunk.loc[trades, "Date-Time"], format="ISO8601", utc=True).dt.as_unit("ns")
        day = times.dt.strftime("%Y-%m-%d")
        clock = times.dt.strftime("%H:%M")
        keep = day.isin(days) & (clock >= session[0]) & (clock < session[1])
        if not keep.any():
            continue
        rows = chunk.loc[trades][keep.to_numpy()]
        q = earlier.loc[rows.index]
        frame = pd.DataFrame({
            "day": day[keep].to_numpy(),
            "trade": rows["Price"].to_numpy() / TICK,
            "mid": (q["Bid Price"] + q["Ask Price"]).to_numpy() / 2 / TICK,
            "spread": (q["Ask Price"] - q["Bid Price"]).to_numpy() / TICK,
            "bid_size": q["Bid Size"].to_numpy(), "ask_size": q["Ask Size"].to_numpy(),
            "size": rows["Volume"].to_numpy(),
            "time": times[keep].astype("int64").to_numpy()})         # nanoseconds; merges fills of one order
        for d, group in frame.groupby("day"):
            parts[d].append(group)
    segments = []
    for d in days:
        if not parts[d]:
            print(f"no trades found on {d} between {session[0]} and {session[1]} UTC")
            continue
        frame = pd.concat(parts[d])
        segment = {name: frame[name].to_numpy(dtype=float) for name in ("trade", "mid", "spread", "bid_size", "ask_size", "size")}
        segment["time"] = frame["time"].to_numpy()
        segment["mid"] = pd.Series(segment["mid"]).ffill().bfill().to_numpy()    # before the session's first quote
        segments.append(segment)
        print(f"{d}: {len(frame):,} trades")
    return segments


def stats(path: Path, out: Path, days=DAYS, session=SESSION, max_rows: Optional[int] = None,
          ric: Optional[str] = None) -> dict:
    start = time.perf_counter()
    segments = trade_segments(path, days, session, max_rows, ric)
    if not segments:
        raise SystemExit("No trades in the chosen days and hours.")
    facts = stylised_facts(segments)
    facts["source"] = {"days": list(days), "session_utc": list(session), "tick": TICK, "ric": ric,
                       "quote": "last with an earlier timestamp",
                       "trades_per_day": [len(s["trade"]) for s in segments]}
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(facts, f)
    print(f"\nE-mini, {', '.join(days)}, {session[0]}-{session[1]} UTC ({time.perf_counter() - start:.0f}s):")
    for label, value in summary_rows(facts):
        print(f"  {label:45} {value}")
    print(f"saved {out} (statistics only, no rows of the data)")
    return facts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect_cmd = commands.add_parser("inspect", help="summarise the file without showing any rows")
    stats_cmd = commands.add_parser("stats", help="statistics in trade time, to compare with the model")
    late_cmd = commands.add_parser("late-quotes", help="do quotes that arrive late change the statistics?")
    for sub in (inspect_cmd, stats_cmd, late_cmd):
        sub.add_argument("path", type=Path, help="the CSV file (kept outside the repository)")
        sub.add_argument("--max-rows", type=int, default=None, help="read only this many rows (for a quick look)")
    for sub in (inspect_cmd, stats_cmd, late_cmd):
        sub.add_argument("--days", nargs="+", default=list(DAYS), help="days to use, YYYY-MM-DD (default 5 and 7 May 2010)")
        sub.add_argument("--session", nargs=2, default=list(SESSION), metavar=("FROM", "TO"),
                         help="hours to use, HH:MM in UTC (default 13:30 20:15)")
    for sub in (stats_cmd, late_cmd):
        sub.add_argument("--ric", default=None,
                         help="the contract to use (needed only if the file holds more than one)")
    stats_cmd.add_argument("--out", type=Path, default=STATS_OUT)
    args = parser.parse_args(argv)
    if not args.path.exists():
        raise SystemExit(f"No such file: {args.path}")
    if args.command == "inspect":
        from experiments.emini_inspect import inspect      # imported here: emini_inspect imports this file
        inspect(args.path, args.max_rows, tuple(args.days), tuple(args.session))
    elif args.command == "late-quotes":
        from experiments.emini_late_quotes import late_quotes      # also imports this file
        late_quotes(args.path, days=tuple(args.days), session=tuple(args.session), max_rows=args.max_rows, ric=args.ric)
    else:
        stats(args.path, args.out, tuple(args.days), tuple(args.session), args.max_rows, args.ric)


if __name__ == "__main__":
    main()
