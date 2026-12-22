"""
Do the E-mini's late quotes change its trade-time statistics? (docs/queue_dynamics/decisions.md, D50.)

    python -m experiments.emini late-quotes PATH_TO_CSV

`stats` takes the last quote with an earlier timestamp than the trade (until 22 December 2026 the last
quote row, D37, which can already show the trade's own effect). D50 found that about half of the units
are traded before their quote update arrives, up to 100 ms later, so either can be out of date. This
computes every
statistic of `stats` three times, with the quote before each trade worked out in three ways
(quotes_before_trades in analysis/late_quotes.py), and prints them side by side. The second way must
give exactly the saved statistics of `stats`, which is checked.

Which way is best can be judged from the first fill of each order: it trades at the best price, so the
fewer first fills away from the quote's best prices, the better that quote.

Only statistics are printed and saved (results/emini/emini_late_quotes.pkl), never rows of the data.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from analysis.late_quotes import QUOTE_VERSIONS, quotes_before_trades
from analysis.stylised import stylised_facts, summary_rows
from experiments import emini
from experiments.trial import check, check_marks

OUT = Path("results/emini/emini_late_quotes.pkl")


def day_rows(path: Path, days, session, max_rows: Optional[int], ric: Optional[str]) -> Dict[str, dict]:
    """The rows of each day up to the end of the session, as arrays: earlier quotes of the day give the
    quote in force at the start."""
    parts: Dict[str, List[dict]] = {day: [] for day in days}
    contracts = set()
    for chunk in emini.read_chunks(path, max_rows):
        if ric is None:
            contracts.update(chunk["#RIC"].unique())
            if len(contracts) > 1:
                raise SystemExit(f"The file holds more than one contract ({', '.join(sorted(contracts))}); "
                                 f"choose one with --ric.")
        else:
            chunk = chunk[chunk["#RIC"] == ric]
        quote = chunk["Type"] == "Quote"
        chunk = chunk[quote | ((chunk["Type"] == "Trade") & chunk["Price"].notna())]
        if chunk.empty:
            continue
        times = pd.to_datetime(chunk["Date-Time"], format="ISO8601", utc=True).dt.as_unit("ns")
        day, clock = times.dt.strftime("%Y-%m-%d").to_numpy(), times.dt.strftime("%H:%M").to_numpy()
        is_quote = (chunk["Type"] == "Quote").to_numpy()
        columns = {"key": times.astype("int64").to_numpy(), "is_quote": is_quote,
                   "price": chunk["Price"].to_numpy() / emini.TICK, "size": chunk["Volume"].to_numpy(),
                   "quotes": chunk[["Bid Price", "Bid Size", "Ask Price", "Ask Size"]].to_numpy()
                   / np.array([emini.TICK, 1, emini.TICK, 1])}
        for d in days:
            use = (day == d) & (clock < session[1]) & (is_quote | (clock >= session[0]))
            if use.any():
                parts[d].append({name: values[use] for name, values in columns.items()})
    return {d: {name: np.concatenate([p[name] for p in ps]) for name in ps[0]} for d, ps in parts.items() if ps}


def segment(rows: dict, quote: np.ndarray) -> dict:
    """One segment for analysis/stylised.py, with the given quote before each trade."""
    trade = ~rows["is_quote"]
    mid = pd.Series((quote[:, 0] + quote[:, 2]) / 2).ffill().bfill().to_numpy()      # as in emini.trade_segments
    return {"trade": rows["price"][trade], "mid": mid, "spread": quote[:, 2] - quote[:, 0],
            "bid_size": quote[:, 1], "ask_size": quote[:, 3], "size": rows["size"][trade], "time": rows["key"][trade]}


def quote_quality(segments: List[dict], now: List[dict]) -> dict:
    """How well a version of the quote fits the trades: of the first fill at each timestamp, the share at
    the best bid or ask, and outside them; and over all trades, the share with a locked or crossed quote
    and the share whose mid-price differs from that by the last row."""
    first = np.concatenate([np.r_[True, s["time"][1:] != s["time"][:-1]] for s in segments])
    join = lambda name, segs=segments: np.concatenate([s[name] for s in segs])
    price, mid, half = join("trade"), join("mid"), join("spread") / 2
    distance = np.abs(price - mid)[first]
    half_first = half[first]
    return {"at_best": float(np.mean(distance == half_first)), "outside": float(np.mean(distance > half_first)),
            "locked": float(np.mean(half <= 0)), "mid_differs": float(np.mean(mid != join("mid", now)))}


def same_numbers(new, saved) -> bool:
    """Whether every number in the saved statistics is the same in the new ones. Entries that only the new
    ones have, added to the code since the others were saved, are not compared."""
    if isinstance(saved, dict):
        return isinstance(new, dict) and all(k in new and same_numbers(new[k], saved[k]) for k in saved)
    a, b = np.asarray(new, dtype=float), np.asarray(saved, dtype=float)
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True))


def late_quotes(path: Path, out: Path = OUT, days=emini.DAYS, session=emini.SESSION, max_rows: Optional[int] = None,
                ric: Optional[str] = None, saved: Path = emini.STATS_OUT) -> dict:
    start = time.perf_counter()
    segments: Dict[str, List[dict]] = {name: [] for name in QUOTE_VERSIONS}
    for day, rows in day_rows(path, days, session, max_rows, ric).items():
        if rows["is_quote"].all():
            continue
        quotes = quotes_before_trades(rows["key"], rows["is_quote"], rows["price"], rows["quotes"])
        for name in QUOTE_VERSIONS:
            segments[name].append(segment(rows, quotes[name]))
        print(f"{day}: {int((~rows['is_quote']).sum()):,} trades", flush=True)
    if not segments["last row"]:
        raise SystemExit("No trades in the chosen days and hours.")
    facts = {name: stylised_facts(segs) for name, segs in segments.items()}
    quality = {name: quote_quality(segs, segments["last row"]) for name, segs in segments.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"facts": facts, "quality": quality, "days": list(days), "session": list(session)}, f)
    print(f"read and measured in {time.perf_counter() - start:.0f}s; saved {out} (statistics only)")
    if saved.exists():
        with open(saved, "rb") as f:
            before = {k: v for k, v in pickle.load(f).items() if k != "source"}
        print(f"'earlier timestamp' gives exactly the statistics saved in {saved}: "
              f"{'yes' if same_numbers(facts['earlier timestamp'], before) else 'NO - do not use this comparison before finding out why'}")
    print_comparison(facts, quality)
    return facts


def print_comparison(facts: dict, quality: dict) -> None:
    columns = {name: dict(summary_rows(facts[name])) for name in QUOTE_VERSIONS}
    line = lambda label, values: print(f"  {label:50}" + "".join(f"{v:>21}" for v in values))
    print("\nthe quote before each trade:")
    line("", QUOTE_VERSIONS)
    for key, label in (("at_best", "first fills at the best bid or ask"), ("outside", "first fills outside the quote"),
                       ("locked", "trades with a locked or crossed quote"), ("mid_differs", "trades whose mid-price differs from 'last row'")):
        line(label, [f"{quality[name][key]:.2%}" for name in QUOTE_VERSIONS])
    print("\nthe statistics of `stats`:")
    line("", QUOTE_VERSIONS)
    for label in columns["last row"]:
        line(label, [columns[name].get(label, "-") for name in QUOTE_VERSIONS])
    line("D38 tests (a) (b) (c)", [check_marks(check(facts[name])) for name in QUOTE_VERSIONS])
