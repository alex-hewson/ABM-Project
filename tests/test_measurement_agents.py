"""
Tests for the measurement agents (abm/measurement_agents.py; docs/measurement_agents/decisions.md,
D47). Run with:
python -m tests.test_measurement_agents   (from the project root)
"""

import dataclasses
import hashlib
import json
import pickle

import numpy as np

from abm.agents.preis import AgentType
from abm.buy_probability import MeanRevertingWalk
from abm.measurement_agents import (EventRecorder, EventSummariser, MidPriceAgent, QueueAgent, TrendAgent,
                                    VolatilityAgent)
from abm.agents.order_splitting import SplittingSettings
from abm.orderbook import OrderBook, Side
from abm.agents.placement import PlacementSettings
from abm.simulation import Shock, run_simulation
from abm.agents.volatility_provider import VolatilitySettings


def check(label, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}")
    assert condition, f"FAILED: {label}"


def raises_value_error(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def small_book():
    book = OrderBook(keep_trades=False)
    for price in (995, 996, 996):
        book.submit_limit_order(Side.BID, price, 0)
    for price in (1000, 1000, 1001, 1003):
        book.submit_limit_order(Side.ASK, price, 0)
    return book


def test_queue_and_mid_price_agents():
    book = small_book()
    queue = QueueAgent(n_steps=3, record_sides=True, snapshot_from=0, keep_levels=True)
    mid = MidPriceAgent()
    queue.observe(book, 0)
    mid.observe(book, 0)
    check("the queue agent publishes the best prices", (queue.best_bid, queue.best_ask) == (996, 1000))
    check("and records the units at each best price",
          queue.best_bid_size_series[0] == 2 and queue.best_ask_size_series[0] == 2)
    check("and the orders on each side and in all", (queue.n_bids_series[0], queue.n_asks_series[0]) == (3, 4)
          and queue.total_orders_series == [7])
    check("it publishes the units at every price level",
          queue.levels[Side.BID] == {995: 1, 996: 2} and queue.levels[Side.ASK] == {1000: 2, 1001: 1, 1003: 1})
    check("the book's shape is keyed by half-tick distance from the mid-price (998)",
          queue.depth_sum == {-6: 1, -4: 2, 4: 2, 6: 1, 10: 1} and queue.n_snapshots == 1)
    check("the mid-price agent publishes and records the mid-price", mid.mid == 998.0 and mid.series == [998.0])
    empty = OrderBook(keep_trades=False)
    mid.observe(empty, 1)
    check("no mid-price while a side of the book is empty", mid.mid is None and mid.series[-1] is None)


def test_volatility_agent_reads_the_mid_price_agent():
    settings = VolatilitySettings(k=1, window=3, long_memory=10)
    mid = MidPriceAgent()
    vol = VolatilityAgent(settings, mid)
    direct = VolatilityAgent(settings)
    rng = np.random.default_rng(0)
    for step, price in enumerate(1000 + np.cumsum(rng.integers(-3, 4, 50))):
        book = OrderBook(keep_trades=False)
        book.submit_limit_order(Side.BID, int(price) - 1, 0)
        book.submit_limit_order(Side.ASK, int(price) + 1, 0)
        mid.observe(book, step)
        vol.observe(book, step)
        direct.update(float(price))
    check(f"its R is the one worked out from the same mid-prices ({vol.ratio:.3f})", vol.ratio == direct.ratio)


def test_trend_agent_publishes_for_the_next_step():
    mid = MidPriceAgent()
    trend = TrendAgent(window=4, orders=(1,), n_steps=6, mid_agent=mid)
    for step in range(6):
        book = OrderBook(keep_trades=False)
        book.submit_limit_order(Side.BID, 999 + 2 * step, 0)
        book.submit_limit_order(Side.ASK, 1001 + 2 * step, 0)      # the mid-price rises 2 a step
        mid.observe(book, step)
        trend.observe(book, step)
    check("nothing until the window has filled, then a straight line carried 4 steps ahead (+8)",
          np.allclose(trend.published[1], [0, 0, 0, 8, 8, 8]))
    check("the move used in a step is the one published at the end of the step before",
          np.allclose(trend.series_in_force()[1], [0, 0, 0, 0, 8, 8]))


def test_event_recorder_and_summariser():
    book = small_book()
    recorder = EventRecorder(book, keep_log=True)
    book._on_trade = recorder.on_trade
    summariser = EventSummariser(recorder, n_steps=5, block=2)
    book.submit_market_order(Side.BID, 0)                  # pre-opening (step -1): not kept
    check("trades before the first step are not kept", recorder.trade_prices == [] and recorder._current == [])
    prices_by_step = {0: [(Side.BID, 1)], 1: [(Side.ASK, 2)], 2: [], 3: [(Side.BID, 1)], 4: [(Side.ASK, 1)]}
    for step in range(5):
        recorder.begin_step(step)
        for side, n in prices_by_step[step]:
            book.submit_market_order(side, step, quantity=n)
        recorder.observe(book, step)
        summariser.observe(book, step)
    check(f"every trade is kept with its step ({recorder.trade_steps}) and price ({recorder.trade_prices})",
          recorder.trade_steps == [0, 1, 1, 3, 4] and recorder.trade_prices == [1000, 996, 996, 1001, 995])
    check("with the mid-price just before each trade", recorder.trade_mids[0] == (996 + 1000) / 2)
    check(f"and the spread just before each trade ({recorder.trade_spreads})",
          recorder.trade_spreads[0] == 1000 - 996)
    check(f"each trade's size, side and order id ({recorder.trade_sizes}, {recorder.trade_sides}, "
          f"{recorder.trade_orders})",
          recorder.trade_sizes == [1] * 5 and recorder.trade_sides == [1, -1, -1, 1, -1]
          and recorder.trade_orders[1] == recorder.trade_orders[2]
          and len(set(recorder.trade_orders)) == 4)
    s = summariser.summaries
    check("blocks of 2 steps: 3 blocks, the last one shorter", len(s["first"]) == 3)
    check("block 0 (steps 0-1): first 1000, last 996, upper median 996, mean",
          (s["first"][0], s["last"][0], s["median"][0]) == (1000, 996, 996)
          and abs(s["mean"][0] - (1000 + 996 + 996) / 3) < 1e-12)
    check("block 1 (steps 2-3) and the short last block (step 4)", s["first"][1] == 1001 and s["first"][2] == 995)
    check("a block of less than one step is refused",
          raises_value_error(lambda: EventSummariser(recorder, n_steps=5, block=0)))


def test_summary_blocks_in_a_run():
    kw = dict(n_agents=125, alpha=0.15, mu=0.025, delta=0.025, lambda_=100, n_steps=600, seed=5,
              record_trade_prices=True, record_trades=True)
    one = run_simulation(**kw)
    three = run_simulation(trade_summary_block=3, **kw)
    check("the block setting does not change the run", np.array_equal(one.trade_prices, three.trade_prices))
    steps, prices = one.trade_steps, one.trade_prices
    ok = all(three.trade_price_steps["last"][b] == prices[(steps // 3) == b][-1]
             for b in range(200) if np.any((steps // 3) == b))
    check("each 3-step block summarises the trades of its three steps", ok and len(three.trade_price_steps["last"]) == 200)


# Every field of a run, for many setups, recorded with the code before D47 (Python 3.14, same seeds).
# A different Python version may draw different random numbers and fail this test without the model
# having changed (as for D23).
BEFORE_D47 = {
    "paper_fast": "69728917b6e3f3ea",
    "paper_fast_norec": "84d4fb78c58aea96",
    "paper_agents": "87d80b924a1d79c9",
    "eq4": "cb1e9d8abdf3a475",
    "vol_linear": "9efddd4def9da0dd",
    "vol_widen_fixed_abs": "7e90fb9da29b5c94",
    "vol_agents": "57688d64b582a20e",
    "splitting": "29f3d596c434824d",
    "splitting_vol": "d45b5d5e3a9aeec0",
    "placement_bmp": "5f4e81503dd59895",
    "placement_student_allow": "a3bff679811534e6",
    "value_news_poisson_shock": "fbadc07926e7831d",
    "momentum": "364c05b91843b608",
    "momentum_value_agents": "381aadac00e4429d",
    "mixes": "b9f9f861cbae20d4",
}
BASE = dict(n_agents=125, alpha=0.15, mu=0.025, delta=0.025, lambda_=100, n_steps=1500, seed=3)
REC = dict(record_sides=True, record_trades=True, record_trade_prices=True, depth_record_from=500,
           depth_record_every=7)


def setups():
    yield "paper_fast", dict(**BASE, **REC)
    yield "paper_fast_norec", dict(**BASE)
    yield "paper_agents", dict(**BASE, **REC, method="agents")
    w = MeanRevertingWalk()
    yield "eq4", dict(**BASE, **REC, taker_flow=w, depth_coupling=10, q_rms=w.stationary_rms)
    yield "vol_linear", dict(**{**BASE, "lambda_": 10}, **REC, taker_flow=MeanRevertingWalk(),
                             volatility=VolatilitySettings(measure="std", k=20, window=200, memory="fading",
                                                           long_memory=1000, form="linear"))
    yield "vol_widen_fixed_abs", dict(**BASE, **REC, taker_flow=MeanRevertingWalk(),
                                      volatility=VolatilitySettings(measure="abs", k=5, window=50, memory="fixed",
                                                                    long_memory=2000, form="widen", coupling=2.0))
    yield "vol_agents", dict(**BASE, **REC, method="agents", taker_flow=MeanRevertingWalk(),
                             volatility=VolatilitySettings(k=5, window=100, long_memory=1000, form="linear"))
    yield "splitting", dict(**{**BASE, "lambda_": 7}, **REC, splitting=SplittingSettings(share=0.85, n_hidden=1, alpha=1.6))
    yield "splitting_vol", dict(**{**BASE, "lambda_": 10}, **REC, splitting=SplittingSettings(share=0.85, n_hidden=2, alpha=1.6),
                                volatility=VolatilitySettings(k=20, window=50, long_memory=20000, form="widen"))
    yield "placement_bmp", dict(**BASE, **REC, splitting=SplittingSettings(), placement=PlacementSettings())
    yield "placement_student_allow", dict(**BASE, **REC, placement=PlacementSettings(rule="student", crossing="allow"))
    yield "value_news_poisson_shock", dict(**BASE, **REC, n_value_traders=30, news_chance=0.01, poisson_chance=0.01,
                                           shock=Shock(step=700, size=60, side=Side.ASK))
    yield "momentum", dict(**BASE, **REC, n_momentum_traders=40, momentum_orders=(1, 2, 3), momentum_window=20)
    yield "momentum_value_agents", dict(**BASE, **REC, method="agents", n_momentum_traders=20, n_value_traders=20,
                                        momentum_orders=(1, 1, 2), momentum_window=10)
    yield "mixes", dict(**BASE, **REC, provider_mix={AgentType(1, 1): 100, AgentType(2, 2): 25},
                        taker_mix={AgentType(1, 1): 100, AgentType(4, 4): 25})


def _digest(value) -> str:
    return hashlib.sha256(pickle.dumps(value, protocol=4)).hexdigest()[:16]


def _as_plain(v):
    if isinstance(v, np.ndarray):
        return (v.dtype.str, v.shape, v.tobytes())
    if isinstance(v, dict):
        return {k: _as_plain(x) for k, x in v.items()}
    return v


# Fields added to SimulationResult after the fingerprints were taken. They record more about the same
# run, so they are left out: the fingerprint still covers every field that existed before.
ADDED_FIELDS = {"trade_sizes", "trade_sides", "trade_orders", "trade_spreads", "trade_bid_sizes",
                "trade_ask_sizes",      # D49
                "queue_dynamics"}       # D50


def whole_run_fingerprint(r) -> str:
    """One hash of every field of the result (the final book by its size, trades and best prices),
    leaving out ADDED_FIELDS."""
    fields = {}
    for f in dataclasses.fields(r):
        if f.name in ADDED_FIELDS:
            continue
        if f.name == "book":
            fields["book"] = [r.book.total_orders(), r.book.n_trades, r.book.best_bid(), r.book.best_ask()]
        else:
            fields[f.name] = _digest(_as_plain(getattr(r, f.name)))
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:16]


def test_trade_segment_uses_the_quote_just_before_each_order():
    """D49: the spread and best sizes are those just before each trade, and every fill of one order
    gets the quote from just before the order's first fill, as in the E-mini data."""
    from experiments.common import trade_segment
    shock_step = 700
    r = run_simulation(**BASE, **REC, shock=Shock(step=shock_step, size=40, side=Side.ASK))
    seg = trade_segment(r)
    keep = r.trade_steps >= 1
    check("one entry per trade, with its real size",
          len(seg["trade"]) == keep.sum() and seg["size"].sum() == r.trade_sizes[keep].sum())
    shock_fills = (r.trade_steps[keep] == shock_step) & (r.trade_sizes[keep] >= 1) \
        & (seg["time"] == seg["time"][(r.trade_steps[keep] == shock_step)][-1])
    check(f"the shock is one order of several fills ({shock_fills.sum()})", shock_fills.sum() > 1)
    for name in ("mid", "spread", "bid_size", "ask_size"):
        values = seg[name][shock_fills]
        check(f"all its fills get the {name} from before its first fill", np.all(values == values[0]))
    first_fill = np.flatnonzero(shock_fills)[0]
    check("which is the quote the recorder saw before that fill",
          seg["spread"][first_fill] == r.trade_spreads[keep][first_fill]
          and seg["bid_size"][first_fill] == r.trade_bid_sizes[keep][first_fill])
    single = ~shock_fills
    check("the other trades (one fill each) keep their own quote",
          np.array_equal(seg["spread"][single], r.trade_spreads[keep][single], equal_nan=True)
          and np.array_equal(seg["ask_size"][single], r.trade_ask_sizes[keep][single]))
    spread_now = r.trade_spreads[keep]
    spread_step_before = (r.best_ask_series - r.best_bid_series)[r.trade_steps[keep] - 1]
    check("and that quote is not the one at the end of the step before",
          np.mean(spread_now == spread_step_before) < 0.5)


def test_runs_are_unchanged_by_d47():
    for name, kw in setups():
        check(f"{name}: every field as before D47", whole_run_fingerprint(run_simulation(**kw)) == BEFORE_D47[name])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\nAll tests passed.")
