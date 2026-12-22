"""
Tests for the quote before each trade when quotes arrive late (analysis/late_quotes.py,
experiments/emini_late_quotes.py), on made-up rows and on the model's own.
Run with: python -m tests.test_emini_late_quotes   (from the project root)
"""

import contextlib
import io
import pickle
import tempfile
from pathlib import Path

import numpy as np

from abm.measurement_agents import QuoteTape
from abm.simulation import run_simulation
from analysis.late_quotes import quotes_before_trades
from analysis.stylised import summary_rows
from experiments import emini
from experiments.emini_late_quotes import late_quotes, same_numbers
from tests.test_emini import HEADER

MS = 1_000_000
NAN = [np.nan] * 4


def check(label, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}")
    assert condition, f"FAILED: {label}"


def versions(rows, **more):
    """rows: (key, trade price) or (key, quote)."""
    return quotes_before_trades([r[0] for r in rows], [isinstance(r[1], tuple) for r in rows],
                                [np.nan if isinstance(r[1], tuple) else r[1] for r in rows],
                                [r[1] if isinstance(r[1], tuple) else NAN for r in rows], **more)


def mids(quotes):
    return ((quotes[:, 0] + quotes[:, 2]) / 2).tolist()


def test_known_rows():
    v = versions([
        (0, (100, 10, 101, 5)),
        (1 * MS, 101), (1 * MS, 101),                        # empties the ask; its quote comes 3 ms later
        (2 * MS, 100),                                       # a sell before that quote: the true mid is 101
        (4 * MS, (100, 10, 102, 9)),
        (5 * MS, (99, 7, 102, 9)), (5 * MS, 100),            # a sell with its own quote written first
        (200 * MS, 102),                                     # no change of the ask within 100 ms: refilled
        (201 * MS, 99),
        (301 * MS, (99, 7, 103, 4)),
        (302 * MS, 103),
    ])
    check("last row: late quotes are missing, and the trade's own quote is seen too early",
          mids(v["last row"]) == [100.5, 100.5, 100.5, 100.5, 100.5, 100.5, 101])
    check("earlier timestamp: the trade's own quote is not seen",
          mids(v["earlier timestamp"]) == [100.5, 100.5, 100.5, 101, 100.5, 100.5, 101])
    check("late quotes moved: the sell after the ask emptied sees the new ask; the bid is still 100 for the sell at 5 ms,"
          " which trades there; the change after 101 ms is not moved",
          mids(v["late quotes moved"]) == [100.5, 100.5, 101, 101, 100.5, 100.5, 101])


def test_both_best_prices_move_together():
    v = versions([(0, (100, 10, 101, 5)), (1 * MS, 101), (2 * MS, 101), (3 * MS, 102), (4 * MS, (101, 3, 102, 9)), (5 * MS, 102)])
    check("the whole quote moves to just after the last trade at the old price",
          v["late quotes moved"][:, [0, 2]].tolist() == [[100, 101], [100, 101], [101, 102], [101, 102]])


def test_nothing_moves_when_no_quote_is_late():
    rng = np.random.default_rng(1)
    rows, bid, ask = [(0, (100, 50, 101, 50))], 50, 50
    for i in range(1, 2000):
        if rng.random() < 0.5:
            rows.append((i * MS, 101))
            ask = ask - 1 if ask > 1 else 50
        else:
            bid = int(rng.integers(1, 99))
        rows.append((i * MS, (100, bid, 101, ask)))
    v = versions(rows)
    check("with every quote at its trade's timestamp, all three ways agree",
          all(np.array_equal(v["last row"], v[k]) for k in v))
    check("no trades, or no quotes: no error", len(versions([(0, (100, 1, 101, 1))])["last row"]) == 0
          and np.isnan(versions([(0, 101)])["late quotes moved"]).all())


def test_model_with_late_quotes():
    """The model's own rows, with 30% of the market orders' quotes 0 to 5 events late (later quotes wait
    behind them): moving late quotes back must get much closer to the true quote."""
    tape = QuoteTape(groups=(1,), start_step=50, keep_truth=True)
    run_simulation(queue_tape=tape, n_agents=125, n_steps=1500, alpha=0.15, mu=0.025, delta=0.025,
                   seed=6, lambda_=7)
    fills = {}
    for ts, price, _, _ in tape.fills:
        fills.setdefault(ts, []).append(price)
    rng, rows, ready = np.random.default_rng(2), [], 0
    truth = []
    events = tape.events
    for i in range(len(events) - 1):
        ts, _, quote = events[i]
        now = ts * MS
        for price in fills.get(ts, []):
            rows.append((now, 0, price))
            truth.append((quote[0] + quote[2]) / 2)
        late = int(rng.integers(0, 5 * MS)) if ts in fills and rng.random() < 0.3 else 0
        ready = max(ready, now + late)
        rows.append((ready, 1, tuple(events[i + 1][2])))
    rows = [(events[0][0] * MS - 1, 1, tuple(events[0][2]))] + rows
    rows.sort(key=lambda r: (r[0], r[1]))
    v = versions([(r[0], r[2]) for r in rows])
    truth = np.array(truth)
    wrong = {k: float(np.mean(np.array(mids(v[k])) != truth)) for k in v}
    check(f"trades with a wrong mid-price: {wrong}", wrong["late quotes moved"] < 0.5 * wrong["last row"] and wrong["last row"] > 0.01)


def test_same_numbers():
    saved = {"a": 1.0, "b": {"c": np.array([1.0, np.nan])}}
    check("equal, also with an entry added since", same_numbers({"a": 1.0, "b": {"c": np.array([1.0, np.nan]), "new": 2}}, saved))
    check("a changed, missing or resized entry is found",
          not same_numbers({"a": 1.1, "b": saved["b"]}, saved) and not same_numbers({"a": 1.0}, saved)
          and not same_numbers({"a": 1.0, "b": {"c": np.array([1.0])}}, saved))


def test_command_repeats_stats():
    rng = np.random.default_rng(3)
    lines, t, bid = [HEADER], 0, 1150.0
    for day in ("2010-05-05", "2010-05-07"):
        t = 12 * 3600 * 10 ** 6                                  # from 12:00, so that quotes come before the session
        for _ in range(3000):
            t += int(rng.integers(1, 8_000_000))
            stamp = lambda us: f"{day}T{us // 3_600_000_000:02d}:{us // 60_000_000 % 60:02d}:{us // 1_000_000 % 60:02d}.{us % 1_000_000:06d}000Z"
            if rng.random() < 0.4:
                lines.append(f"ESc1,Market Price,{stamp(t)},Trade,{bid + 0.25 * rng.integers(0, 2):.2f},{rng.integers(1, 9)},,,,")
                t += int(rng.choice([0, 0, 40, 30_000]))
            bid += 0.25 * rng.choice([0, 0, 0, 1, -1])
            lines.append(f"ESc1,Market Price,{stamp(t)},Quote,,,{bid:.2f},{rng.integers(1, 99)},{bid + 0.25:.2f},{rng.integers(1, 99)}")
    with tempfile.TemporaryDirectory() as tmp:
        path, saved, out = Path(tmp) / "x.csv", Path(tmp) / "stats.pkl", Path(tmp) / "late.pkl"
        path.write_text("\n".join(lines) + "\n")
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            emini.stats(path, saved)
            late_quotes(path, out, saved=saved)
        with open(out, "rb") as f:
            kept = pickle.load(f)
    check("'earlier timestamp' repeats `stats` exactly", "statistics saved in" in text.getvalue() and ": yes" in text.getvalue())
    check("the three versions are saved", list(kept["facts"]) == ["last row", "earlier timestamp", "late quotes moved"])
    labels = [label for label, _ in summary_rows(kept["facts"]["last row"])]
    check("no two rows of the table share a label", len(labels) == len(set(labels)))
    check("no row of the data is printed", not any(line in text.getvalue() for line in lines[1:]))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nAll tests passed.")
