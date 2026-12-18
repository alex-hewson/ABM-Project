"""
Tests for the reorganised step loop (docs/simulation/decisions.md, D48): the shared agent interface
(abm/agents/base.py), the choice of who acts (abm/turns.py) and the step processes
(abm/step_processes.py). Run with:
python -m tests.test_step_loop   (from the project root)
"""

import random

from abm.agents.base import Conditions
from abm.agents.momentum_trader import MomentumBuyChances, MomentumTrader
from abm.agents.order_splitting import SplittingSettings
from abm.agents.placement import PlacementSettings
from abm.agents.preis import AgentType, LiquidityProvider, LiquidityTaker
from abm.agents.value_trader import ValueTrader
from abm.agents.volatility_provider import VolatilitySettings
from abm.buy_probability import ConstantSide, MeanRevertingWalk
from abm.orderbook import OrderBook, OrderResult, Side
from abm.simulation import Shock, run_simulation
from abm.step_processes import Eq4Depth, ShockOrder, TakerFlow, SHOCK_AGENT_ID
from abm.turns import Phase
from tests.test_measurement_agents import BASE, REC, whole_run_fingerprint


def check(label, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}")
    assert condition, f"FAILED: {label}"


def raises_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return True
    return False


def quoted_book(bid=99, ask=101, units=1):
    book = OrderBook()
    for _ in range(units):
        book.submit_limit_order(Side.BID, bid, 0)
        book.submit_limit_order(Side.ASK, ask, 0)
    return book


# ---------------------------------------------------------------------------------------------- #
# Each kind of agent reads its own part of the Conditions
# ---------------------------------------------------------------------------------------------- #

def test_each_agent_acts_on_its_part_of_the_conditions():
    rng = random.Random(0)
    book = quoted_book()
    taker = LiquidityTaker(agent_id=1, mu=1.0, q_taker=0.0)            # on its own it always sells
    outcome = taker.act(book, 1, Conditions(start_price=100, q=1.0), rng)
    check("taker: the shared q(t) = 1 overrides its own q_taker = 0 (a buy)",
          outcome is OrderResult.EXECUTED and book.trades[-1].aggressor_side is Side.BID)

    book = quoted_book()
    trader = ValueTrader(agent_id=2, mu=1.0, shift=0.0)
    check("value trader: a limit order, so act returns None",
          trader.act(book, 1, Conditions(start_price=100, true_value=103.0), rng) is None)
    check("value trader: bids at the true value from the conditions (103), so it buys at the ask",
          book.trades[-1].price == 101 and book.trades[-1].aggressor_side is Side.BID)

    book = quoted_book()
    momentum = MomentumTrader(agent_id=3, mu=1.0, order=2)
    outcome = momentum.act(book, 1, Conditions(start_price=100, momentum_buy_chance={2: 0.0}), rng)
    check("momentum trader: reads its own order's buy chance (0: a sell)",
          outcome is OrderResult.EXECUTED and book.trades[-1].aggressor_side is Side.ASK)

    book = OrderBook()
    provider = LiquidityProvider(agent_id=4, alpha=1.0, q_provider=1.0, lambda_=1e9)
    for t in range(200):
        provider.act(book, t, Conditions(start_price=1000, lambda_=1e-9), rng)
    check("provider: uses lambda(t) from the conditions (all bids at the start price), not its own 1e9",
          book.depth_profile(Side.BID) == {1000: 200})


def test_turn_and_coin_are_shared():
    rng = random.Random(1)
    slow = LiquidityTaker(agent_id=1, mu=1.0, q_taker=0.5, interval=3, offset=1)
    check("takes_turn: only on its turn (t + offset a multiple of 3)",
          [t for t in range(9) if slow.takes_turn(t, rng)] == [2, 5, 8])
    never = ValueTrader(agent_id=2, mu=0.0, shift=0.0)
    check("takes_turn: rate 0 never acts", not any(never.takes_turn(t, rng) for t in range(100)))
    check("the rate is alpha for providers and mu for the others",
          LiquidityProvider(agent_id=0, alpha=0.3, q_provider=0.5, lambda_=1).rate == 0.3
          and MomentumTrader(agent_id=0, mu=0.2, order=1).rate == 0.2)


# ---------------------------------------------------------------------------------------------- #
# Who acts (abm/turns.py)
# ---------------------------------------------------------------------------------------------- #

def test_phase_chooses_the_agents_on_their_turn():
    agents = [LiquidityTaker(agent_id=i, mu=1.0, q_taker=0.5, interval=2, size=2, offset=i % 2) for i in range(6)]
    for fast in (True, False):
        phase = Phase([agents], fast, random.Random(2))
        for t in range(4):
            acting = list(phase.acting(t))
            on_turn = [a for a in agents if (t + a.offset) % 2 == 0]
            check(f"{'fast' if fast else 'per-agent'}, step {t}: with rate 1 exactly the agents on their turn act, once each",
                  sorted(a.agent_id for a in acting) == sorted(a.agent_id for a in on_turn))


def test_phase_rate_is_respected():
    agents = [LiquidityTaker(agent_id=i, mu=0.3, q_taker=0.5) for i in range(200)]
    for fast in (True, False):
        phase = Phase([agents], fast, random.Random(3))
        n = sum(len(list(phase.acting(t))) for t in range(200))
        check(f"{'fast' if fast else 'per-agent'}: about 0.3 x 200 x 200 = 12000 turns taken ({n})",
              abs(n - 12000) < 400)


def test_phase_needs_one_rate_per_group():
    mixed = [LiquidityTaker(agent_id=0, mu=0.1, q_taker=0.5), LiquidityTaker(agent_id=1, mu=0.2, q_taker=0.5)]
    check("a group with two rates is refused", raises_value_error(Phase, [mixed], True, random.Random(0)))


# ---------------------------------------------------------------------------------------------- #
# Step processes (abm/step_processes.py)
# ---------------------------------------------------------------------------------------------- #

def test_eq4_depth():
    rule = Eq4Depth(lambda_0=10.0, q_rms=0.1, coupling=2.0, n_steps=1)
    conditions = Conditions(start_price=100, q=0.6)
    rule.start_of_step(conditions, OrderBook(), 0)
    check("Eq. 4: 10 x (1 + |0.6 - 0.5| / 0.1 x 2) = 30, given to the providers and recorded",
          abs(conditions.lambda_ - 30.0) < 1e-12 and abs(rule.series[0] - 30.0) < 1e-12)


def test_taker_flow_records_the_q_used_then_advances():
    flow = TakerFlow(ConstantSide(0.7), random.Random(0), n_steps=3)
    for step in range(3):
        conditions = Conditions(start_price=100)
        flow.start_of_step(conditions, OrderBook(), step)
        check(f"step {step}: q(t) = 0.7 is given to the takers", conditions.q == 0.7)
        flow.after_trading(OrderBook(), step, step)
    check("q(t) recorded for every step", list(flow.series) == [0.7, 0.7, 0.7])


def test_shock_order():
    book = OrderBook()
    for _ in range(3):
        book.submit_limit_order(Side.ASK, 101, 0)
    shock = ShockOrder(at_step=2, size=5, side=Side.BID)
    shock.after_trading(book, 11, 1)
    check("no order before its step", book.n_trades == 0)
    shock.after_trading(book, 12, 2)
    check("a 5-unit buy against 3 units: 3 trade, 2 unfilled",
          book.volume_traded == 3 and shock.unfilled == 2 and book.trades[-1].aggressor_agent_id == SHOCK_AGENT_ID)


def test_momentum_buy_chances():
    chances = MomentumBuyChances(orders=(1,), window=5, scale=1.0)
    early = [chances.update({1: 3.0}, full=True)[1] for _ in range(5)]
    check("no chance other than 1/2 until `window` predictions have been seen", early == [0.5] * 5)
    later = chances.update({1: 3.0}, full=True)[1]
    check("a move of one typical size gives 1/2 + 1/2 tanh(1) = 0.881", abs(later - 0.8807970779778823) < 1e-12)
    still = MomentumBuyChances(orders=(1,), window=5, scale=1.0)
    for _ in range(10):
        still.update({1: 3.0}, full=False)
    check("while the trend agent's window is not full, nothing is learnt", still.typical[1].count == 0)


# ---------------------------------------------------------------------------------------------- #
# Whole runs: identical to before D48
# ---------------------------------------------------------------------------------------------- #

# Every field of a run, recorded with the code before D48 (commit a76fa32, Python 3.14, same seeds).
# These add to the 15 setups of BEFORE_D47 (tests/test_measurement_agents.py), which D48 also keeps:
# the per-agent method with Eq. 4, splitting, placement and the outside orders, and the edge cases of
# the random order (every taker a value trader or a momentum trader, mixed types with both).
BEFORE_D48 = {
    "eq4_agents": "8f4a90224e8d2476",
    "splitting_agents": "e40ab5ed45e4d2df",
    "placement_agents": "fec5d950a976c85c",
    "value_news_poisson_shock_agents": "b84b11091d684812",
    "mixes_agents": "9c5912a2f132d5c4",
    "all_value": "76420b27272f5717",
    "all_value_agents": "f4fa6a90eae68c33",
    "all_momentum": "1f74d2074d1c063c",
    "value_momentum_mixes": "4970e6bac8c7f1d2",
    "flow_vol_mix_shock": "819c03512ce728ba",
    "no_true_value_step": "c36783bb6c352564",
}


def setups():
    w = MeanRevertingWalk()
    yield "eq4_agents", dict(**BASE, **REC, method="agents", taker_flow=w, depth_coupling=10, q_rms=w.stationary_rms)
    yield "splitting_agents", dict(**{**BASE, "lambda_": 7}, **REC, method="agents",
                                   splitting=SplittingSettings(share=0.5, n_hidden=2))
    yield "placement_agents", dict(**BASE, **REC, method="agents", placement=PlacementSettings())
    yield "value_news_poisson_shock_agents", dict(**BASE, **REC, method="agents", n_value_traders=30, news_chance=0.01,
                                                  poisson_chance=0.01, shock=Shock(step=700, size=60, side=Side.BID))
    yield "mixes_agents", dict(**BASE, **REC, method="agents", provider_mix={AgentType(1, 1): 100, AgentType(2, 2): 25},
                               taker_mix={AgentType(1, 1): 100, AgentType(4, 4): 25})
    yield "all_value", dict(**BASE, **REC, n_value_traders=125)
    yield "all_value_agents", dict(**BASE, **REC, method="agents", n_value_traders=125)
    yield "all_momentum", dict(**BASE, **REC, n_momentum_traders=125, momentum_orders=(1,), momentum_window=10)
    yield "value_momentum_mixes", dict(**BASE, **REC, n_value_traders=20, n_momentum_traders=20, momentum_orders=(2, 3),
                                       momentum_window=15, taker_mix={AgentType(1, 1): 65, AgentType(2, 2): 20},
                                       provider_mix={AgentType(1, 1): 100, AgentType(3, 3): 25})
    yield "flow_vol_mix_shock", dict(**{**BASE, "lambda_": 20}, **REC, taker_flow=MeanRevertingWalk(),
                                     volatility=VolatilitySettings(k=5, window=50, long_memory=500),
                                     provider_mix={AgentType(1, 1): 100, AgentType(2, 2): 25},
                                     shock=Shock(step=900, size=80))
    yield "no_true_value_step", dict(**BASE, **REC, n_value_traders=30, true_value_step=0.0)


def test_runs_are_unchanged_by_d48():
    for name, kw in setups():
        check(f"{name}: every field as before D48", whole_run_fingerprint(run_simulation(**kw)) == BEFORE_D48[name])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\nAll tests passed.")
