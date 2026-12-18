"""
Tests for the E-mini data tools (experiments/emini.py, experiments/emini_inspect.py), on small made-up
files in the same format.
Run with: python -m tests.test_emini   (from the project root)
"""

import contextlib
import io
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
    check("the other contract's quote is not used", list(s["mid"]) == [26000.5, 26000.5, 26001.5])
    check("a quote row with only the ask size changes only that",
          list(s["ask_size"]) == [35, 7, 9] and list(s["bid_size"]) == [40, 40, 4])
    check("inspect counts the trade that shares its quote's timestamp", survey.trades_quote_same_time == 1)
    check("and finds no trade outside its own contract's quote", survey.trades_outside_quote == 0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\nAll tests passed.")
