"""
Tests for the E-mini data tools (experiments/emini.py, experiments/emini_inspect.py), on small made-up
files in the same format.
Run with: python -m tests.test_emini   (from the project root)
"""

import contextlib
import io
import random
import tempfile
from pathlib import Path

from experiments import emini, emini_inspect


def check(label, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}")
    assert condition, f"FAILED: {label}"


HEADER = "#RIC,Domain,Date-Time,Type,Price,Volume,Bid Price,Bid Size,Ask Price,Ask Size"
ROWS = [
    "ESZ6,Market Price,2026-09-01T13:30:00.000000001Z,Quote,,,6500.00,40,6500.25,35",
    "ESZ6,Market Price,2026-09-01T13:30:00.100000000Z,Trade,6500.25,3,,,,",
    "ESZ6,Market Price,2026-09-01T13:30:00.100000000Z,Trade,6500.50,7,,,,",     # same timestamp: a sweep
    "ESZ6,Market Price,2026-09-01T13:30:00.200000000Z,Quote,,,6500.25,10,6500.75,12",
    "ESZ6,Market Price,2026-09-01T14:00:00.000000000Z,Trade,6500.25,1,,,,",
    "ESH7,Market Price,2026-09-02T13:30:00.000000000Z,Quote,,,6550.00,5,6550.25,6",
    "ESZ6,Market Price,2026-09-02T13:30:00.000000000Z,Correction,6500.25,1,,,,",
]


def test_inspect_summarises_without_rows():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sample.csv"
        path.write_text("\n".join([HEADER, *ROWS]) + "\n")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            s = emini_inspect.inspect(path)
        text = out.getvalue()
    check("every row counted", s.rows == 7)
    check("contracts and types counted", s.by_ric["ESZ6"] == 6 and s.by_type["Trade"] == 3 and s.by_type["Quote"] == 3)
    check("tick size found from the prices", abs(s.tick() - 0.25) < 1e-9)
    check("two trades sharing a timestamp found once", s.same_time_trades == 1)
    check("spreads of 1 and 2 ticks", s.spreads[0.25] == 2 and s.spreads[0.5] == 1)
    check("timestamp format reported with nanoseconds", "9 digits after the seconds" in text)
    check("two calendar days", len(s.days) == 2)
    check("unknown row types reported", "Correction 1" in text)
    check("the sweep's second fill is priced above the ask in force", s.trades_outside_quote == 1)
    check("no trade is before its contract's first quote or shares its quote's timestamp",
          s.trades_no_quote == 0 and s.trades_quote_same_time == 0)
    check("no row of the data is printed", not any(row in text for row in ROWS) and "6500.25,3" not in text)


def test_trades_get_the_last_quote_before_them_and_the_session_is_kept():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sample.csv"
        path.write_text("\n".join([HEADER, *ROWS]) + "\n")
        with contextlib.redirect_stdout(io.StringIO()):
            segments = emini.trade_segments(path, days=("2026-09-01",), session=("13:00", "15:00"), ric="ESZ6")
            only_first = emini.trade_segments(path, days=("2026-09-01",), session=("13:00", "13:45"), ric="ESZ6")
            out = Path(tmp) / "stats.pkl"
            facts = emini.stats(path, out, days=("2026-09-01",), session=("13:00", "15:00"), ric="ESZ6")
        saved = out.exists()
    s = segments[0]
    check("the three trades of that day, in ticks", list(s["trade"]) == [6500.25 / 0.25, 6500.5 / 0.25, 6500.25 / 0.25])
    check("each trade has the last quote before it",
          s["mid"][0] == (6500 + 6500.25) / 2 / 0.25 and s["mid"][2] == (6500.25 + 6500.75) / 2 / 0.25
          and list(s["spread"]) == [1, 1, 2] and list(s["bid_size"]) == [40, 40, 10])
    check("each trade keeps its timestamp, in time order", len(s["time"]) == 3 and all(s["time"][1:] >= s["time"][:-1]))
    check("trades outside the hours chosen are left out", len(only_first[0]["trade"]) == 2)
    check("the Correction row and the other day are not used", len(segments) == 1)
    check("statistics saved, without the series", saved and facts["n_trades"] == 3 and "trade" not in facts["source"])
    check("the contract used is saved", facts["source"]["ric"] == "ESZ6")


def _write(tmp, rows):
    path = Path(tmp) / "sample.csv"
    path.write_text("\n".join([HEADER, *rows]) + "\n")
    return path


def test_a_file_with_two_contracts_needs_ric():
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(tmp, ROWS)
        message = ""
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                emini.trade_segments(path, days=("2026-09-01",), session=("13:00", "15:00"))
        except SystemExit as stop:
            message = str(stop)
    check("reading stops, naming both contracts", "ESH7" in message and "ESZ6" in message)


def test_quotes_stay_with_their_contract_and_update_field_by_field():
    rows = [
        "ESZ6,Market Price,2026-09-01T13:30:00.000Z,Quote,,,6500.00,40,6500.25,35",
        "ESH7,Market Price,2026-09-01T13:30:00.050Z,Quote,,,6550.00,5,6550.25,6",    # another contract
        "ESZ6,Market Price,2026-09-01T13:30:00.100Z,Trade,6500.25,3,,,,",
        "ESZ6,Market Price,2026-09-01T13:30:00.200Z,Quote,,,,,,7",                    # only the ask size
        "ESZ6,Market Price,2026-09-01T13:30:00.300Z,Trade,6500.00,1,,,,",
        "ESZ6,Market Price,2026-09-01T13:30:00.400Z,Quote,,,6500.25,4,6500.50,9",
        "ESZ6,Market Price,2026-09-01T13:30:00.400Z,Trade,6500.50,2,,,,",            # same time as its quote
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = _write(tmp, rows)
        with contextlib.redirect_stdout(io.StringIO()):
            s = emini.trade_segments(path, days=("2026-09-01",), session=("13:00", "15:00"), ric="ESZ6")[0]
            survey = emini_inspect.inspect(path)
    check("the other contract's quote is not used", list(s["mid"]) == [26000.5, 26000.5, 26000.5])
    check("a quote row with only the ask size changes only that",
          list(s["ask_size"])[:2] == [35, 7] and list(s["bid_size"])[:2] == [40, 40])
    check("a quote with the trade's own timestamp is not used: it may already show the trade's effect (D50)",
          (s["bid_size"][2], s["ask_size"][2]) == (40, 7))
    check("inspect counts the trade that shares its quote's timestamp", survey.trades_quote_same_time == 1)
    check("and finds no trade outside its own contract's quote", survey.trades_outside_quote == 0)


def test_every_trade_has_the_last_quote_with_an_earlier_timestamp():
    """Against a plain row-by-row search, on random rows with many shared timestamps and small chunks."""
    rng, rows, plain, t = random.Random(4), [], [], 0
    for _ in range(1500):
        t += rng.choice([0, 0, 1, 2])
        stamp = f"2026-09-01T13:{30 + t // 60000:02d}:{t // 1000 % 60:02d}.{t % 1000:03d}000000Z"
        bid = 26000 + rng.randrange(5)
        if not rows or rng.random() < 0.6:
            quote = (bid, rng.randrange(1, 99), bid + rng.randrange(1, 3), rng.randrange(1, 99))
            rows.append(f"ESZ6,Market Price,{stamp},Quote,,,{quote[0] / 4},{quote[1]},{quote[2] / 4},{quote[3]}")
            plain.append((t, quote))
        else:
            rows.append(f"ESZ6,Market Price,{stamp},Trade,{bid / 4},1,,,,")
            plain.append((t, None))
    expected = []
    for i, (when, quote) in enumerate(plain):
        if quote is None:
            earlier = [q for t0, q in plain[:i] if q is not None and t0 < when]
            expected.append(earlier[-1] if earlier else None)
    chunk = emini.CHUNK
    try:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(tmp, rows)
            for emini.CHUNK in (chunk, 7):
                with contextlib.redirect_stdout(io.StringIO()):
                    s = emini.trade_segments(path, days=("2026-09-01",), session=("13:00", "15:00"))[0]
                got = list(zip(s["mid"], s["spread"], s["bid_size"], s["ask_size"]))
                check(f"{len(got)} trades, chunks of {emini.CHUNK}", len(got) == len(expected) > 400 and all(
                    g == ((q[0] + q[2]) / 2, q[2] - q[0], q[1], q[3]) for g, q in zip(got, expected) if q is not None))
    finally:
        emini.CHUNK = chunk


def test_breakdown_compares_the_last_quote_with_the_last_earlier_one():
    rows = [
        "ESZ6,Market Price,2026-09-01T13:30:00.000Z,Quote,,,100.00,10,100.25,5",
        "ESZ6,Market Price,2026-09-01T13:30:01.000Z,Trade,100.25,2,,,,",      # first fill, quote earlier, at ask
        "ESZ6,Market Price,2026-09-01T13:30:02.000Z,Quote,,,100.00,10,100.50,4",   # as if caused by the trades below
        "ESZ6,Market Price,2026-09-01T13:30:02.000Z,Trade,100.25,3,,,,",      # first fill: at the mid of its last quote
        "ESZ6,Market Price,2026-09-01T13:30:02.000Z,Trade,100.50,1,,,,",      # later fill: at the ask of its last quote
        "ESZ6,Market Price,2026-09-01T13:30:03.000Z,Quote,,,100.25,6,100.50,4",
        "ESZ6,Market Price,2026-09-01T13:30:03.000Z,Trade,100.25,1,,,,",      # first fill: at the bid of its last quote
        "ESZ6,Market Price,2026-09-01T21:00:00.000Z,Trade,100.25,1,,,,",      # outside the hours chosen
    ]
    surveys = []
    chunk = emini.CHUNK
    try:
        for size in (chunk, 2, 1):            # timestamps that span two chunks give the same counts
            emini.CHUNK = size
            with tempfile.TemporaryDirectory() as tmp:
                path = _write(tmp, rows)
                with contextlib.redirect_stdout(io.StringIO()):
                    surveys.append(emini_inspect.inspect(path, days=("2026-09-01",), session=("13:00", "15:00")))
    finally:
        emini.CHUNK = chunk
    at_bid, inside, at_ask, above_ask = (emini_inspect.POSITIONS.index(name) for name in ("at bid", "inside", "at ask", "above ask"))
    buy, sell, at_mid = (emini_inspect.SIDES.index(name) for name in ("buy", "sell", "at mid"))
    s = surveys[0]
    check("only the trades in the hours chosen", s.session_trades == 4)
    check("place against the last quote, by fill and quote timing",
          s.by_last_quote == {(0, 0, at_ask): 1, (0, 1, inside): 1, (1, 1, at_ask): 1, (0, 1, at_bid): 1})
    check("same-time trades placed against the last quote with an earlier timestamp",
          s.by_earlier_quote == {(0, at_ask): 1, (1, above_ask): 1, (0, inside): 1})
    check("their side by each quote",
          s.sides == {(0, at_mid, buy): 1, (1, buy, buy): 1, (0, sell, at_mid): 1})
    check("the same counts with chunks of two rows and of one",
          all((x.by_last_quote, x.by_earlier_quote, x.sides) == (s.by_last_quote, s.by_earlier_quote, s.sides)
              for x in surveys[1:]))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\nAll tests passed.")
