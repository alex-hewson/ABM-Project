"""
Tests for the queue dynamics at the best prices (analysis/queue_dynamics.py, the QuoteTape in
abm/measurement_agents.py, experiments/queue_dynamics.py; docs/queue_dynamics/decisions.md, D50).
Run with: python -m tests.test_queue_dynamics   (from the project root)
"""

import contextlib
import io
import pickle
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from abm.agents.placement import PlacementSettings
from abm.measurement_agents import QuoteTape
from abm.simulation import run_simulation
from analysis.late_quotes import LateQuoteCheck, LateQuoteMatcher, cancelled_part
from analysis.queue_dynamics import BID, ASK, QueueMeter, RowBatcher, combine, measures, v_bin
from experiments import queue_dynamics as qd
from tests.test_measurement_agents import whole_run_fingerprint


def check(label, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}")
    assert condition, f"FAILED: {label}"


# A made-up stream in raw units (unit 1). Each entry: key, list of rows ("q", quote) or ("t", price, size).
STREAM = [
    (1, [("t", 101, 3), ("q", (100, 10, 101, 5))]),           # ask: 3 traded, queue 8 -> 5: a market order only
    (2, [("q", (100, 14, 101, 5))]),                          # bid: +4, net limit orders
    (3, [("q", (100, 12, 101, 7))]),                          # bid: -2, net cancellations; ask: +2, limit orders
    (4, [("t", 100, 12), ("q", (99, 6, 101, 7))]),            # bid emptied by a trade of 12; mid down
    (5, [("q", (100, 2, 101, 7))]),                           # bid back at 100: a better price, the queue refilled; mid up
]
START = (100, 10, 101, 8)


def feed(stream, meter, start=START, shuffle_seed=None):
    batcher = RowBatcher(meter)
    batcher.set_state(start)
    rng = random.Random(shuffle_seed)
    for key, rows in stream:
        rows = list(rows)
        if shuffle_seed is not None:
            rng.shuffle(rows)
        for row in rows:
            if row[0] == "q":
                batcher.quote(key, row[1])
            else:
                batcher.trade(key, row[1], row[2])
    batcher.flush()
    return meter


def test_known_stream():
    meter = feed(STREAM, QueueMeter(unit=1.0, keep_log=True))
    s = meter.scalars
    check("5 batches, all touching a best queue", s["batches"] == 5 and s["batches_touching"] == 5)
    check("2 trades of 15 units in 2 batches", (s["trades"], s["trade_units"], s["trade_batches"]) == (2, 15, 2))
    check("one queue emptied and one better price opened", (s["emptied"], s["improved"]) == (1, 1))
    check("the emptied queue's price came back next: refilled", (s["refilled"], s["stepped_on"]) == (1, 0))
    check("two mid-price moves", s["mid_moves"] == 2)
    check("the unchanged-price batches as (key, side, dV, T, N)",
          meter.log == [(1, ASK, -3, 3, 0), (2, BID, 4, 0, 4), (3, BID, -2, 0, -2), (3, ASK, 2, 0, 2)])
    b = meter.bins
    eight, twelve = v_bin(8), v_bin(12)                       # both in [8, 16)
    check("queues of 8-16 touched 5 times (ask 8, bid 10, 14, the bid of 12 that emptied, ask 5 is [4, 8))",
          b["touched"][eight] == 4 and b["touched"][v_bin(5)] == 1 and eight == twelve)
    check("of those: market orders 2 (ask 8 and the emptied bid), limit 1, cancel 1, emptied 1",
          (b["market"][eight], b["limit"][eight], b["cancel"][eight], b["emptied"][eight]) == (2, 1, 1, 1))
    check("F and D use only the unchanged-price batches: dV of -3, +4 and -2 in [8, 16)",
          b["same"][eight] == 3 and b["sum_dv"][eight] == -1 and b["sum_dv2"][eight] == 29)
    check("before emptying the queue was 12, after it the new best queue 6",
          meter.moves["emptied_from"][v_bin(12)] == 1 and meter.moves["after_emptied"][v_bin(6)] == 1)
    check("the 4 batches before the first move count towards 'down', the one before the second towards 'up'",
          meter.down.sum() == 4 and meter.up.sum() == 1)
    m = measures(meter.summary(), min_batches=1)
    check(f"per trade: units added {m['added_per_trade']}, cancelled {m['cancelled_per_trade']}, traded {m['traded_at_best_per_trade']}",
          (m["added_per_trade"], m["cancelled_per_trade"], m["traded_at_best_per_trade"]) == (3.0, 1.0, 7.5))


def test_order_within_a_timestamp_does_not_matter():
    plain = feed(STREAM, QueueMeter()).summary()
    for seed in range(5):
        mixed = feed(STREAM, QueueMeter(), shuffle_seed=seed).summary()
        same = all(np.array_equal(plain["bins"][k], mixed["bins"][k]) for k in plain["bins"]) \
            and plain["scalars"] == mixed["scalars"]
        check(f"rows of each timestamp shuffled (seed {seed}): the same sums", same)


def test_units_bad_rows_and_combine():
    halves = feed(STREAM, QueueMeter(unit=2.0))
    check("with a unit of 2 the queue of 8 falls in [4, 8)", halves.bins["touched"][v_bin(4)] >= 1)
    meter = QueueMeter()
    batcher = RowBatcher(meter)
    batcher.set_state(START)
    batcher.quote(1, (100, 10, 100, 8))                       # locked
    batcher.quote(2, (100, 10, 101, 8))
    batcher.trade(3, 101, float("nan"))                       # a trade without a size
    batcher.flush()
    check("a locked quote and a trade without a size are left out and counted",
          meter.scalars["skipped_quote"] == 2 and meter.scalars["skipped_size"] == 1 and meter.scalars["batches"] == 0)
    a, b = feed(STREAM, QueueMeter()).summary(), feed(STREAM, QueueMeter()).summary()
    both = combine([a, b])
    check("combine adds the sums", both["scalars"]["trades"] == 4 and np.array_equal(both["bins"]["touched"], 2 * a["bins"]["touched"]))


KW = dict(n_agents=125, alpha=0.15, mu=0.025, delta=0.025, n_steps=400, seed=6)


def expected_from_events(tape):
    """What each event did to the queues at the best prices, from the events themselves (their kind,
    side, price and size, and the fills), for every side whose best price the event did not change:
    (timestamp, side, dV, T, N) as the batch method should give it."""
    fills = {}
    for ts, price, size, _ in tape.fills:
        fills.setdefault(ts, []).append((price, size))
    afters = [before for _, _, before in tape.events[1:]] + [tape.last_quote]
    out = []
    for (ts, event, before), after in zip(tape.events, afters):
        for side, side_enum in ((BID, "BID"), (ASK, "ASK")):
            p0, p1 = before[2 * side], after[2 * side]
            if p0 != p1 or p0 != p0:
                continue
            t = sum(size for price, size in fills.get(ts, []) if price == p0)
            n = 0
            if event.side.name == side_enum and event.price == p0:
                n = event.rested if event.kind == "limit" else (-event.quantity if event.kind == "cancel" else 0)
            if n or t:
                out.append((ts, side, n - t, t, n))
    return out


def test_model_rows_give_back_the_true_events():
    for name, extra in (("fixed depth, lambda_0 = 7", dict(lambda_=7)),
                        ("Bouchaud et al. placement", dict(lambda_=100, placement=PlacementSettings()))):
        plain = run_simulation(**KW, **extra)
        tape = QuoteTape(groups=(1,), start_step=50, keep_truth=True)
        r = run_simulation(queue_tape=tape, **KW, **extra)
        check(f"{name}: the tape does not change the run", whole_run_fingerprint(plain) == whole_run_fingerprint(r))
        log = [(k, side, dv, t, n) for k, side, dv, t, n in tape.meters[1].log]
        expected = expected_from_events(tape)
        check(f"{name}: every event read back exactly ({len(expected):,} changes of a best queue)",
              log == expected and len(expected) > 1000)


def test_grouping_check():
    tape = QuoteTape(groups=(1, 3, 10), start_step=50)
    r = run_simulation(queue_tape=tape, **KW, lambda_=7)
    s = {k: r.queue_dynamics[k]["scalars"] for k in (1, 3, 10)}
    check("every grouping sees the same trades", s[1]["trades"] == s[3]["trades"] == s[10]["trades"] > 0)
    check(f"bigger groups make fewer batches ({s[1]['batches']}, {s[3]['batches']}, {s[10]['batches']})",
          s[1]["batches"] > s[3]["batches"] > s[10]["batches"])


def test_late_quote_check_known_stream():
    """Times in nanoseconds; the queues start at bid 100 x 10, ask 101 x 8."""
    stream = [
        (1_000_000, [("t", 101, 3)]),                              # a trade; its quote comes 500 ns later
        (1_000_500, [("q", (100, 10, 101, 5))]),
        (2_000_000, [("q", (100, 6, 101, 5))]),                    # a quote 4 lower; its trade comes 2,000 ns later
        (2_002_000, [("t", 100, 4)]),
        (3_000_000, [("t", 100, 6)]),                              # empties the bid; the quote comes 5,000 ns later
        (3_005_000, [("q", (99, 7, 101, 5))]),
        (9_000_000, [("t", 101, 2), ("q", (99, 7, 102, 9))]),      # the ask empties: 2 traded, 3 cancelled
        (9_000_800, [("t", 101, 1)]),                              # one of the 3 was traded, reported 800 ns later
    ]
    late = feed(stream, LateQuoteCheck(), start=(100, 10, 101, 8))
    late.end_segment()
    s = late.summary()
    c, d = s["counts"], s["delays"]
    check("4 trades at the best price, 3 of them unmatched", (c["trades"], c["changed"], c["unmatched"]) == (4, 1, 3))
    check("the matched one's queue fell by more than was traded", c["changed_exact"] == 0)
    check("late: one within 1 us, one within 10 us, one within 10 ms",
          d["late"].tolist() == [1, 1, 0, 0, 1, 0, 0, 0])
    check("late: units agree for the 3 and for the 6", d["late_exact"][:2].tolist() == [1, 1])
    check("early: units agree for the 4, 2 us after its quote", d["early_exact"].tolist() == [0, 1, 0, 0, 0, 0, 0, 0])
    same, within = cancelled_part(s)
    check("emptied queues of 6 and 5: 9 of 11 look cancelled by timestamp, 8 within 1 us, 2 within 10 us",
          np.allclose([same, within[0], within[1]], [9 / 11, 8 / 11, 2 / 11]))
    check("a longer window never adds to the cancelled part", np.all(np.diff(within) <= 1e-12))


def test_late_quotes_matched_known_stream():
    """A trade whose quote comes late counts with it; one whose side stays put for over 100 ms does not move."""
    ms = 1_000_000
    stream = [
        (1 * ms, [("t", 101, 3), ("t", 100, 2)]),                  # both sides hit; neither quote has changed yet
        (2 * ms, [("q", (100, 10, 101, 5))]),                      # the ask's quote: 8 -> 5
        (101 * ms, [("q", (100, 8, 101, 5))]),                     # the bid's quote, 100 ms after the trade: 10 -> 8
        (300 * ms, [("t", 101, 1)]),                               # no change within 100 ms: refilled at once
        (401 * ms, [("q", (100, 8, 101, 4))]),                     # 101 ms later: a cancellation
        (500 * ms, [("t", 101, 4)]), (501 * ms, [("t", 101, 1)]),  # two trades empty the ask of 4 (1 of them hidden)
        (502 * ms, [("q", (100, 8, 102, 6))]),
    ]
    meter = QueueMeter(keep_log=True)
    feed(stream, LateQuoteMatcher(meter)).end_segment()
    check("(key, side, dV, T, N) at an unchanged best price",
          meter.log == [(2 * ms, ASK, -3, 3, 0), (101 * ms, BID, -2, 2, 0), (300 * ms, ASK, 0, 1, 1), (401 * ms, ASK, -1, 0, -1)])
    b, s = meter.bins, meter.scalars
    check("the emptied ask of 4 was traded, not cancelled",
          b["emptied"].sum() == 1 and measures(meter.summary())["emptied_cancelled"] <= 0)
    check("no trade is lost and none is counted twice", s["trades"] == 5 and s["trade_units"] == 11 and b["sum_traded"].sum() == 11)
    plain = QueueMeter()
    feed(stream, plain).end_segment()
    check("the batches, quote changes and moves of the mid-price stay as they were",
          all(plain.scalars[k] == s[k] for k in ("batches", "quote_changes", "mid_moves", "emptied", "improved")))


def test_late_quote_check_on_the_model():
    """The model's own rows, with the quote after each market order moved to a later (or the trade to a
    later) timestamp: the check must see it, and recover what was traded from the queues that emptied."""
    tape = QuoteTape(groups=(1,), start_step=50, keep_truth=True)
    run_simulation(queue_tape=tape, **KW, lambda_=7)
    fills = {}
    for ts, price, size, _ in tape.fills:
        fills.setdefault(ts, []).append(("t", price, size))
    quotes = [q for _, _, q in tape.events]
    step = 1_000_000                                               # events 1 ms apart
    results, matches = {}, {}
    for name, quote_late, trade_late in (("together", 0, 0), ("quotes late", 500, 0), ("trades late", 0, 500)):
        stream = []
        for (ts, event, _), after in zip(tape.events, quotes[1:]):
            is_trade = ts in fills
            rows = [(ts * step + (trade_late if is_trade else 0), fills.get(ts, [])),
                    (ts * step + (quote_late if is_trade else 0), [("q", after)])]
            stream += sorted((r for r in rows if r[1]), key=lambda r: r[0])
        late, matched = LateQuoteCheck(), QueueMeter()
        batcher = RowBatcher(late, LateQuoteMatcher(matched, window=1_000))
        batcher.set_state(quotes[0])
        for key, rows in stream:
            for row in rows:
                batcher.quote(key, row[1]) if row[0] == "q" else batcher.trade(key, row[1], row[2])
        batcher.end_segment()
        results[name] = late.summary()
        matches[name] = matched.summary()
    a, b, c = (results[k] for k in ("together", "quotes late", "trades late"))
    n = a["counts"]["trades"]
    check(f"rows as written: every trade matched exactly ({n:,} trades)",
          a["counts"]["unmatched"] == 0 and a["counts"]["changed_exact"] == n > 100)
    check("quotes 500 ns late: every trade unmatched, then matched within 1 us",
          b["counts"]["unmatched"] == b["counts"]["trades"] == b["delays"]["late_exact"][0] == n)
    check("trades 500 ns late: those still at the best price match the quote just before them",
          c["delays"]["early_exact"][0] == c["counts"]["unmatched"] > 100)
    truth = cancelled_part(a)[0]
    true, late = matches["together"], matches["quotes late"]
    check("quotes 500 ns late, matched to their trades: every sum by queue size is the true one",
          all(np.array_equal(true["bins"][k], late["bins"][k]) for k in true["bins"])
          and all(np.array_equal(true["moves"][k], late["moves"][k]) for k in true["moves"]))
    plain = QueueMeter()
    feed([(ts, fills.get(ts, []) + [("q", q)]) for (ts, _, _), q in zip(tape.events, quotes[1:])], plain, start=quotes[0]).end_segment()
    check("matching changes nothing when no quote is late",
          all(np.array_equal(plain.bins[k], true["bins"][k]) for k in plain.bins) and plain.scalars == true["scalars"]
          and np.array_equal(plain.up, true["up"]))
    for name, s in (("quotes", b), ("trades", c)):
        same, within = cancelled_part(s)
        check(f"{name} late: emptied queues look cancelled ({same:.0%}) by timestamp, right ({truth:.0%}) within 1 us",
              s["emptied_units"].sum() > 0 and same > 0.9 and np.isclose(within[0], truth))


HEADER = "#RIC,Domain,Date-Time,Type,Price,Volume,Bid Price,Bid Size,Ask Price,Ask Size"
EMINI_ROWS = [
    "ESc1,Market Price,2010-05-05T13:00:00.000000000Z,Quote,,,1150.00,20,1150.25,16",   # before the session
    "ESc1,Market Price,2010-05-05T13:30:00.100000000Z,Trade,1150.25,6,,,,",              # a market order of 6
    "ESc1,Market Price,2010-05-05T13:30:00.100000000Z,Quote,,,1150.00,20,1150.25,10",
    "ESc1,Market Price,2010-05-05T13:30:00.200000000Z,Quote,,,1150.00,28,1150.25,10",   # bid +8
    "ESc1,Market Price,2010-05-05T13:30:00.300000000Z,Trade,1150.00,2,,,,",
    "ESc1,Market Price,2010-05-05T13:30:00.300000000Z,Trade,1150.00,,,,,",              # no size: left out
    "ESc1,Market Price,2010-05-05T20:30:00.000000000Z,Quote,,,1151.00,5,1151.25,5",     # after the session
    "ESc1,Market Price,2010-05-06T14:00:00.000000000Z,Quote,,,1100.00,5,1100.25,5",     # not one of the days
    "ESc1,Market Price,2010-05-07T13:31:00.000000000Z,Quote,,,1160.00,40,1160.25,40",   # a new day: no quote before
    "ESc1,Market Price,2010-05-07T13:31:01.000000000Z,Quote,,,1160.00,30,1160.25,40",   # bid -10
]


def test_emini_command_on_a_made_up_file():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sample.csv"
        path.write_text("\n".join([HEADER, *EMINI_ROWS]) + "\n")
        out = Path(tmp) / "emini_queue.pkl"
        with contextlib.redirect_stdout(io.StringIO()):
            qd.main(["emini", str(path), "--out", str(out)])
        with open(out, "rb") as f:
            saved = pickle.load(f)
        s = saved["sums"]["scalars"]
        late = saved["late_quotes"]["counts"]
        check("the late-quote check is saved: one trade, whose quote changed by its size at its own timestamp",
              (late["trades"], late["changed"], late["changed_exact"], late["unmatched"]) == (1, 1, 1, 0))
        check("only sums are saved, in units of 2 contracts", saved["unit"] == 2.0 and set(saved["sums"]) == {"unit", "bins", "moves", "up", "down", "scalars"})
        check(f"3 batches measured: the trade, +8 on the bid, and -10 on the second day ({s['batches']})", s["batches"] == 3)
        check("the batch with a trade without a size is left out", s["skipped_size"] == 1)
        check("the quote before the session starts the day; the first quote of 7 May only sets the state",
              s["trades"] == 1 and s["trade_units"] == 6)
        b = saved["sums"]["bins"]
        check("in units of 2 contracts: the ask of 16 is 8, the bid of 20 is 10, the bid of 40 is 20",
              b["touched"][v_bin(8)] == 2 and b["touched"][v_bin(20)] == 1)


def test_model_job_runs_without_pandas():
    """The cluster has no pandas: only the E-mini command may need it."""
    code = ("import sys; sys.modules['pandas'] = None\n"            # makes `import pandas` fail
            "from experiments import queue_dynamics as qd\n"
            "sums = qd.run_one((0, 0, 60, 20))\n"
            "assert sorted(sums) == [1, 3, 10] and sums[1]['scalars']['batches'] > 0\n")
    done = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
                          capture_output=True, text=True)
    check(f"a model job runs without pandas {done.stderr[-300:]}", done.returncode == 0)


def test_model_job_and_collect():
    with tempfile.TemporaryDirectory() as tmp:
        tiny = ["--n-runs", "1", "--n-steps", "600", "--skip", "200", "--workers", "1", "--out-dir", tmp]
        with contextlib.redirect_stdout(io.StringIO()):
            qd.main(["run", "--index", "0", *tiny])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            qd.main(["collect", "--out-dir", tmp, "--emini", str(Path(tmp) / "none.pkl")])
        check("collect works without the E-mini and with one of the two jobs", "1 of 2 jobs finished" in out.getvalue())
        check("it draws both figures",
              all((Path(tmp) / f).exists() for f in ("queue_dynamics.png", "queue_dynamics_events.png")))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\nAll tests passed.")
