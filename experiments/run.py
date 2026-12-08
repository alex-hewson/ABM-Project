"""
Experiment runner for the Preis et al. (2006) figures: runs many independent simulations and saves
the quantities the figures need to one results file. experiments/plot.py draws the figures from it.

Parameters are the paper's (alpha=0.15, mu=0.025, delta=0.025, lambda_0=100, q_provider = 0.5).
--flow chooses how the takers' buy probability q_taker behaves (docs/decisions.md, D16-D19):

    symmetric        constant 1/2                           Fig. 2
    bounded          bounded random walk (Fig. 3a)          Fig. 3a/3b
    mean-reverting   mean-reverting random walk (Fig. 3c)   Fig. 3c/3d

--depth-coupling C (with --flow mean-reverting) makes the providers' entry depth follow Eq. 4,
lambda(t) = lambda_0 (1 + |q(t) - 1/2| / sqrt(<(q - 1/2)^2>) * C), for Fig. 4 (paper: C = 10).

--value-fraction F turns that share of the takers into value traders (abm/agents/value_trader.py;
docs/decisions.md, D28), e.g. 0.2 gives 25, 50 and 100 of them for N_A = 125, 250 and 500.
--true-value-step sets how much the true value they estimate moves each step (news), and
--value-spread how far apart their estimates are (docs/decisions.md, D30).
--news-chance P gives each step a chance P that news makes the true value jump (needs value traders;
docs/decisions.md, D32), by a random size around --news-jump ticks (spread --news-jump-spread).
--poisson-chance P adds the Poisson trader (docs/decisions.md, D34): with chance P each step it places
one market order of --poisson-rate units per step since its last order, buy or sell at random.

--provider-types and --taker-types give the agents different speeds and order sizes (abm/agents/preis.py,
AgentType; docs/decisions.md, D27). Each K is a type that gets a chance to act every K steps and
places orders of K units; the agents are split equally between the types listed, e.g.
--taker-types 4 makes every taker place 4-unit orders every 4 steps, --provider-types 1 2 4 gives a
third of the providers each type.

--momentum-fraction F turns that share of the takers into momentum traders (abm/agents/momentum_trader.py,
MomentumTrader; docs/decisions.md, D31), which follow the trend of the last --momentum-window
mid-prices. --momentum-orders lists how many derivatives they see (1, 2 or 3; split equally), and
--momentum-scale how strong a signal, in units of its typical size, makes them fairly sure.

Each flow is a separate experiment with its own results file. Every run stores:
    - RMS price change at ~80 lags from 1 to n_steps/10, for all five price definitions in
      analysis/prices.py (H(delta tau) is derived from these at plot time; see analysis/hurst.py)
    - |price increment| histograms for delta tau = 200, 400, 800, 1600, for all five definitions,
      plus a count of any increments too large for the last bin (none expected; checked when plotting)
    - order book depth around the midpoint over the last 10^4 steps (N_A = 500 only)
    - the mid-price path (N_A = 250, seed 0 only)
    - the autocorrelation of price changes over 50-step intervals, signed and absolute, at lags of
      1 to 100 intervals (analysis/autocorr.py), for all five price definitions
    - with a random-walk flow: summary statistics of q_taker, including <(q - 1/2)^2> (Eq. 4)
    - with depth coupling: the mean and largest entry depth lambda(t)
    - with news: the steps at which the true value jumped, and the jumps
    - with the Poisson trader: the steps, sizes and unfilled parts of its orders

Runs are independent (one seed each), so they are spread over CPU cores. Each run is also saved
the moment it finishes (see checkpoint.py), so an interrupted experiment can be continued with
--resume. Resuming with a larger --n-runs extends it.

Usage (paper scale is the default: 10^6 steps, 50 runs per N_A; expect hours per flow):
    python -m experiments.run --n-steps 100000 --n-runs 4        # quick check (symmetric)
    python -m experiments.run --out results/fig2.pkl             # Fig. 2 data
    python -m experiments.run --flow bounded --out results/phase1/fig3_bounded.pkl
    python -m experiments.run --flow mean-reverting --out results/phase1/fig3_mean_reverting.pkl
    python -m experiments.run --flow mean-reverting --depth-coupling 10 --out results/phase1/fig4.pkl
    python -m experiments.run --value-fraction 0.2 --out results/value20.pkl     # 20% value traders
    ... add --resume to continue after an interruption
"""

from __future__ import annotations

import argparse
import os
import pickle
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import numpy as np

from abm.buy_probability import BoundedRandomWalk, MeanRevertingWalk
from abm.simulation import run_simulation
from abm.agents.preis import AgentType
from analysis.autocorr import change_autocorrelations
from analysis.hurst import log_spaced_taus, rms_at_lags
from analysis.prices import PRICE_DEFINITIONS, mid_gaps, price_series
from analysis.returns import return_counts
from experiments.provenance import git_info, describe
from experiments.checkpoint import (atomic_pickle, parts_dir_for, has_parts, save_meta, load_meta,
                                    save_part, load_parts, check_compatible)

RESULTS_FORMAT = 3           # bump when what each run stores changes, so old files aren't mixed in
PARAMS = dict(alpha=0.15, mu=0.025, delta=0.025, lambda_=100, q_provider=0.5, q_taker=0.5)
AGENT_COUNTS = (125, 250, 500)
PATH_AGENTS = 250            # price path is kept for this N_A (seed 0)
DEPTH_AGENTS = 500           # depth profile and return distributions are plotted for this N_A
DEPTH_WINDOW = 10_000        # depth profile: averaged over this many final steps
RETURN_TAUS = (200, 400, 800, 1600)
LAG_POINTS = 80              # number of log-spaced lags (from 1 to n_steps/10) at which RMS is stored
AUTOCORR_INTERVAL = 50       # autocorrelations are of price changes over this many steps ...
AUTOCORR_MAX_LAG = 100       # ... at lags of 1 to this many intervals (so up to 5,000 steps apart)

# Order-flow processes for the takers' buy probability (decisions D16-D19). "symmetric" means no
# process: every taker keeps q_taker = 1/2, exactly the Fig. 2 model.
FLOWS = {
    "symmetric": None,
    "bounded": BoundedRandomWalk,
    "mean-reverting": MeanRevertingWalk,
}


def make_flow(name: str):
    """A NEW flow process for one run (None for "symmetric"). A process carries its position from
    step to step, so reusing one across runs would start later runs where the previous one stopped;
    building it here, inside each job, guarantees every run starts from q = 1/2."""
    if name not in FLOWS:
        raise ValueError(f"unknown flow {name!r}; choose from {tuple(FLOWS)}")
    process_class = FLOWS[name]
    return None if process_class is None else process_class()


def describe_flow(name: str) -> Optional[dict]:
    """The flow's settings, as saved in the results file (None for "symmetric", which keeps
    symmetric files identical in format to those made before flows existed)."""
    flow = make_flow(name)
    if flow is None:
        return None
    return {"name": name, "step": flow.step, "half_width": flow.K * flow.step, "centre": flow.centre}


def describe_entry_depth(flow_name: str, depth_coupling: float) -> Optional[dict]:
    """The Eq. 4 settings, as saved in the results file (None when the entry depth is fixed, which
    keeps those files identical in format to ones made before Eq. 4 was added)."""
    if depth_coupling == 0:
        return None
    flow = make_flow(flow_name)
    return {"c_lambda": depth_coupling, "lambda_0": PARAMS["lambda_"], "q_rms": flow.stationary_rms}


def split_into_types(kinds, n: int) -> Optional[dict]:
    """{AgentType(k, k): count} with n agents split as equally as possible between the kinds listed
    (the first ones get one more when n does not divide evenly). None or an empty list means the
    paper's agents."""
    if not kinds:
        return None
    base, extra = divmod(n, len(kinds))
    mix = {}
    for i, k in enumerate(kinds):
        mix[AgentType(k, k)] = mix.get(AgentType(k, k), 0) + base + (1 if i < extra else 0)
    return mix


def describe_agent_types(provider_types, taker_types) -> Optional[dict]:
    """The agent types, as saved in the results file (None when every agent is the paper's, which
    keeps those files identical in format to ones made before agent types were added)."""
    if not provider_types and not taker_types:
        return None
    return {"providers": list(provider_types or [1]), "takers": list(taker_types or [1])}


def describe_momentum_traders(fraction: float, orders, window: int, scale: float) -> Optional[dict]:
    """The momentum trader settings, as saved in the results file (None when there are none)."""
    if fraction == 0:
        return None
    return {"fraction": fraction, "orders": list(orders), "window": window, "scale": scale}


def describe_value_traders(fraction: float, true_value_step: float, spread: float) -> Optional[dict]:
    """The value trader settings, as saved in the results file (None when there are none, which
    keeps those files identical in format to ones made before value traders were added)."""
    if fraction == 0:
        return None
    return {"fraction": fraction, "true_value_step": true_value_step, "spread": spread}


def describe_news(chance: float, jump: float, spread: float) -> Optional[dict]:
    """The news settings, as saved in the results file (None when there is no news)."""
    if chance == 0:
        return None
    return {"chance": chance, "jump": jump, "spread": spread}


def describe_poisson_trader(chance: float, rate: float) -> Optional[dict]:
    """The Poisson trader's settings, as saved in the results file (None when there is none)."""
    if chance == 0:
        return None
    return {"chance": chance, "rate": rate}


def make_bin_edges(grid_step: float, min_ticks: float = 1.0, max_ticks: float = 50_000.0,
                   n_points: int = 52) -> np.ndarray:
    """Log-spaced |increment| bin edges for a price series that only takes multiples of
    grid_step (0.5 for the mid-price -- the average of two integer prices; 1.0 for a trade
    price -- an actual traded, integer, price). Edges sit half a grid step off every multiple of
    grid_step, so every bin holds exactly one grid value at the low end (and more at the high end,
    where consecutive log-spaced points are more than one grid step apart). Using edges built for
    the wrong grid spacing leaves alternating bins empty -- e.g. edges for the 0.5 grid, applied to
    an integer series, catch an integer in one bin and nothing in the next -- which shows up as a
    zigzag in the plotted distribution (this happened for the trade-price definitions in an earlier
    version; see docs/decisions.md, D15). The range goes to 50,000 ticks (about 11 bins per factor of
    10), well past the +-4,000 ticks of the fat-tailed distributions in the paper's Fig. 4."""
    min_i = max(1, round(min_ticks / grid_step))
    max_i = round(max_ticks / grid_step)
    idx = np.unique(np.round(np.logspace(np.log10(min_i), np.log10(max_i), n_points)))
    return (idx - 0.5) * grid_step


# One edge set per price definition: 0.5-tick grid for the mid-price, 1-tick grid for the trade
# prices ("mean" isn't exactly on the 1-tick grid, since it averages several trade prices, but
# it's not concentrated on a sparser grid either, so the 1-tick edges are a reasonable fit).
RETURN_BIN_EDGES = {"mid": make_bin_edges(0.5),
                    **{name: make_bin_edges(1.0) for name in ("last", "first", "median", "mean")}}
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def run_one(job):
    """One independent simulation, reduced to the quantities the figures need.
    job = (n_agents, seed, n_steps, flow name, depth coupling C_lambda, value traders, agent types,
    momentum traders, news, Poisson trader). value traders = (share of the takers, true value step,
    mean shift); agent types = (provider kinds, taker kinds), see split_into_types; news = (chance per
    step, mean jump, spread of the jumps); Poisson trader = (chance per step, units per step waited).
    The parts after the depth coupling can be left off the job, which means none."""
    n_agents, seed, n_steps, flow_name, depth_coupling, *rest = job
    value_fraction, true_value_step, value_spread = rest[0] if rest else (0.0, 1.0, 50.0)
    provider_kinds, taker_kinds = rest[1] if len(rest) > 1 else ((), ())
    momentum_fraction, momentum_orders, momentum_window, momentum_scale = rest[2] if len(rest) > 2 else (0.0, (1,), 50, 1.0)
    news_chance, news_jump, news_jump_spread = rest[3] if len(rest) > 3 else (0.0, 30.0, 10.0)
    poisson_chance, poisson_rate = rest[4] if len(rest) > 4 else (0.0, 0.03)
    n_value_traders = round(value_fraction * n_agents)
    # Rounded separately, two shares can come to one more than N_A (e.g. 30% + 70% of 125 rounds to
    # 38 + 88); the momentum traders then give way.
    n_momentum_traders = min(round(momentum_fraction * n_agents), n_agents - n_value_traders)
    flow = make_flow(flow_name)                 # fresh for this run
    q_rms = flow.stationary_rms if depth_coupling > 0 else None      # Eq. 4's sqrt(<(q - 1/2)^2>)
    record_depth = n_agents == DEPTH_AGENTS
    result = run_simulation(
        n_agents=n_agents, n_steps=n_steps, seed=seed,
        depth_record_from=max(0, n_steps - DEPTH_WINDOW) if record_depth else None,
        keep_trades=False,            # millions of Trade objects per run otherwise
        record_trade_prices=True,
        taker_flow=flow,
        depth_coupling=depth_coupling,
        q_rms=q_rms,
        n_value_traders=n_value_traders,
        true_value_step=true_value_step,
        value_spread=value_spread,
        news_chance=news_chance,
        news_jump=news_jump,
        news_jump_spread=news_jump_spread,
        poisson_chance=poisson_chance,
        poisson_rate=poisson_rate,
        provider_mix=split_into_types(provider_kinds, n_agents),
        taker_mix=split_into_types(taker_kinds, n_agents - n_value_traders - n_momentum_traders),
        n_momentum_traders=n_momentum_traders,
        momentum_orders=momentum_orders,
        momentum_window=momentum_window,
        momentum_scale=momentum_scale,
        **PARAMS,
    )

    taus = np.array(log_spaced_taus(1, n_steps // 10, LAG_POINTS))
    rms, counts, overflow, autocorr, mid_path = {}, {}, {}, {}, None
    autocorr_lags = min(AUTOCORR_MAX_LAG, n_steps // AUTOCORR_INTERVAL // 4)    # short trial runs: fewer lags
    for name in PRICE_DEFINITIONS:
        try:
            prices = price_series(result, name)
        except ValueError as error:
            raise ValueError(f"N_A={n_agents}, seed={seed}, price={name}: {error}") from error
        rms[name] = rms_at_lags(prices, taus)
        counts[name] = {tau: return_counts(prices, tau, RETURN_BIN_EDGES[name], absolute=True)
                        for tau in RETURN_TAUS if tau < n_steps}
        # Increments past the last bin edge are left out of the histogram, so count them to be sure
        # none are being lost.
        overflow[name] = {tau: int(np.sum(np.abs(prices[tau:] - prices[:-tau]) >= RETURN_BIN_EDGES[name][-1]))
                          for tau in RETURN_TAUS if tau < n_steps}
        if autocorr_lags >= 1:
            autocorr[name] = change_autocorrelations(prices, AUTOCORR_INTERVAL, autocorr_lags)
        if name == "mid":
            mid_path = prices

    q_stats = None
    if flow is not None:
        q = result.q_taker_series
        q_stats = {"mean_sq_dev": float(np.mean((q - flow.centre) ** 2)),   # <(q - 1/2)^2>, for Eq. 4
                   "std": float(q.std()), "min": float(q.min()), "max": float(q.max())}
    lambda_stats = None
    if depth_coupling > 0:
        lam = result.lambda_series
        lambda_stats = {"mean": float(lam.mean()), "max": float(lam.max())}

    return {
        "n_agents": n_agents,
        "seed": seed,
        "taus": taus,
        "rms": rms,                    # {price definition: RMS price change at each lag in taus}
        "return_counts": counts,       # {price definition: {delta tau: histogram counts of |increment|}}
        "return_overflow": overflow,   # {price definition: {delta tau: increments past the last bin}}
        "autocorr": autocorr,          # {price definition: {"signed": ..., "absolute": ...}} over lags 1, 2, ...
        "depth_sum": result.depth_profile_sum,
        "n_depth_snapshots": result.n_depth_snapshots,
        "mean_orders": float(np.mean(result.total_orders_series)),
        "mid_gaps": mid_gaps(result),  # steps with one side of the book empty (the last mid-price is carried)
        "n_trades": result.n_trades,
        "n_match_failures": result.n_match_failures,
        "price_path": mid_path if (n_agents == PATH_AGENTS and seed == 0) else None,   # mid-price
        "q_stats": q_stats,            # None for the symmetric flow
        "lambda_stats": lambda_stats,  # None unless the entry depth follows Eq. 4
        "news_steps": result.news_steps,   # steps at the end of which the true value jumped (empty without news)
        "news_jumps": result.news_jumps,   # each jump, in ticks
        "poisson_steps": result.poisson_steps,      # steps at the end of which the Poisson trader placed an order
        "poisson_sizes": result.poisson_sizes,      # each order's size in units, + buy, - sell
        "poisson_unfilled": result.poisson_unfilled,
    }


# Settings that must match for saved runs to be combined with new ones.
CHECKED_SETTINGS = ("format", "n_steps", "params", "return_bin_edges", "depth_window",
                    "price_definitions", "lag_points", "flow", "entry_depth", "value_traders", "agent_types",
                    "momentum_traders", "news", "poisson_trader")


def make_config(n_steps: int, git: dict, flow_name: str = "symmetric", depth_coupling: float = 0.0,
                value: tuple = (0.0, 1.0, 50.0), types: tuple = ((), ()),
                momentum: tuple = (0.0, (1,), 50, 1.0), news: tuple = (0.0, 30.0, 10.0),
                poisson: tuple = (0.0, 0.03)) -> dict:
    """The settings that define an experiment; saved with the results and checked on --resume.
    value = (share of the takers that are value traders, true value step, mean shift)."""
    return {"format": RESULTS_FORMAT, "n_steps": n_steps, "params": PARAMS,
            "return_bin_edges": RETURN_BIN_EDGES, "depth_window": DEPTH_WINDOW,
            "price_definitions": PRICE_DEFINITIONS, "lag_points": LAG_POINTS,
            "flow": describe_flow(flow_name), "entry_depth": describe_entry_depth(flow_name, depth_coupling),
            "value_traders": describe_value_traders(*value),
            "agent_types": describe_agent_types(*types),
            "momentum_traders": describe_momentum_traders(*momentum),
            "news": describe_news(*news),
            "poisson_trader": describe_poisson_trader(*poisson),
            "autocorr": {"interval": AUTOCORR_INTERVAL, "max_lag": AUTOCORR_MAX_LAG},
            "git": git}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--flow", choices=tuple(FLOWS), default="symmetric",
                        help="how the takers' buy probability behaves (default: symmetric, Fig. 2)")
    parser.add_argument("--depth-coupling", type=float, default=0.0,
                        help="C_lambda in Eq. 4 (Fig. 4: 10); needs --flow mean-reverting. Default 0: fixed depth")
    parser.add_argument("--value-fraction", type=float, default=0.0,
                        help="share of the takers that are value traders, 0 to 1 (default 0: none)")
    parser.add_argument("--true-value-step", type=float, default=1.0,
                        help="how much the true value moves each step: the standard deviation, in ticks (default 1)")
    parser.add_argument("--value-spread", type=float, default=50.0,
                        help="mean distance of a value trader's own value from the true value, in ticks (default 50)")
    parser.add_argument("--news-chance", type=float, default=0.0,
                        help="chance each step that news makes the true value jump, e.g. 0.0001 (default 0: none)")
    parser.add_argument("--news-jump", type=float, default=30.0,
                        help="mean size of a news jump, in ticks (default 30)")
    parser.add_argument("--news-jump-spread", type=float, default=10.0,
                        help="standard deviation of the jump size, in ticks (default 10)")
    parser.add_argument("--poisson-chance", type=float, default=0.0,
                        help="chance each step that the Poisson trader places a large order, e.g. 0.0001 (default 0: none)")
    parser.add_argument("--poisson-rate", type=float, default=0.03,
                        help="units its order grows by per step since its last order (default 0.03)")
    parser.add_argument("--n-steps", type=int, default=1_000_000)
    parser.add_argument("--n-runs", type=int, default=50, help="runs per N_A")
    parser.add_argument("--momentum-fraction", type=float, default=0.0,
                        help="share of the takers that are momentum traders, 0 to 1 (default 0: none)")
    parser.add_argument("--momentum-orders", type=int, nargs="+", default=[1], choices=(1, 2, 3),
                        help="how many derivatives they see; several are split equally (default 1)")
    parser.add_argument("--momentum-window", type=int, default=50,
                        help="steps of past mid-prices they read the trend from (default 50)")
    parser.add_argument("--momentum-scale", type=float, default=1.0,
                        help="signal, in units of its typical size, that makes them fairly sure (default 1)")
    parser.add_argument("--provider-types", type=int, nargs="+", default=None, metavar="K",
                        help="provider types: K = a chance every K steps, orders of K units (default: 1, the paper's)")
    parser.add_argument("--taker-types", type=int, nargs="+", default=None, metavar="K",
                        help="taker types, in the same form (default: 1, the paper's)")
    parser.add_argument("--agent-counts", type=int, nargs="+", default=list(AGENT_COUNTS),
                        help=f"which N_A to run (default: all of {AGENT_COUNTS})")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--out", type=Path, default=None,
                        help="results file (default: results/<flow>.pkl)")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted experiment, skipping runs already saved")
    parser.add_argument("--allow-code-change", action="store_true",
                        help="with --resume: accept saved runs made at a different git commit")
    args = parser.parse_args(argv)
    if args.depth_coupling < 0:
        raise SystemExit("--depth-coupling must be 0 or more")
    if args.depth_coupling > 0 and args.flow != "mean-reverting":
        raise SystemExit("--depth-coupling needs --flow mean-reverting: Eq. 4 is defined for the paper's "
                         "mean-reverting walk, and its sqrt(<(q - 1/2)^2>) is derived for that walk (D19)")
    if not (0 <= args.value_fraction <= 1):
        raise SystemExit("--value-fraction must be between 0 and 1")
    value = (args.value_fraction, args.true_value_step, args.value_spread)
    if any(k < 1 for k in (args.provider_types or []) + (args.taker_types or [])):
        raise SystemExit("--provider-types and --taker-types must be 1 or more")
    types = (tuple(args.provider_types or ()), tuple(args.taker_types or ()))
    if not (0 <= args.momentum_fraction <= 1) or args.momentum_fraction + args.value_fraction > 1:
        raise SystemExit("--momentum-fraction must be between 0 and 1, and together with --value-fraction at most 1")
    momentum = (args.momentum_fraction, tuple(args.momentum_orders), args.momentum_window, args.momentum_scale)
    if not (0 <= args.news_chance <= 1):
        raise SystemExit("--news-chance must be between 0 and 1")
    if args.news_chance > 0 and args.value_fraction == 0:
        raise SystemExit("--news-chance needs --value-fraction: news moves the true value, which only value traders see")
    if args.news_jump < 0 or args.news_jump_spread < 0:
        raise SystemExit("--news-jump and --news-jump-spread must be 0 or more")
    news = (args.news_chance, args.news_jump, args.news_jump_spread)
    if not (0 <= args.poisson_chance <= 1) or args.poisson_rate <= 0:
        raise SystemExit("--poisson-chance must be between 0 and 1, and --poisson-rate above 0")
    poisson = (args.poisson_chance, args.poisson_rate)
    if args.out is None:
        suffix = f"_c{args.depth_coupling:g}" if args.depth_coupling > 0 else ""
        suffix += f"_v{args.value_fraction:g}" if args.value_fraction > 0 else ""
        args.out = RESULTS_DIR / f"{args.flow}{suffix}.pkl"

    # Captured before the runs start, so it describes the code the workers actually load.
    git = git_info()
    config = make_config(args.n_steps, git, args.flow, args.depth_coupling, value, types, momentum, news, poisson)

    parts_dir = parts_dir_for(args.out)
    if has_parts(parts_dir) and not args.resume:
        raise SystemExit(f"Partial results from an earlier, unfinished run exist in {parts_dir}.\n"
                         f"  To continue that run, add --resume.\n"
                         f"  To start over, delete that folder or choose a different --out.")

    # With --resume, runs come from two places: the parts of an interrupted run, and the final
    # results file of an earlier completed run (so an experiment can be extended with more seeds).
    finished = {}
    saved_configs = []
    if args.resume and args.out.exists():
        with open(args.out, "rb") as f:
            previous = pickle.load(f)
        saved_configs.append(previous["config"])
        finished.update({(r["n_agents"], r["seed"]): r for r in previous["runs"]})
    if args.resume and has_parts(parts_dir):
        saved_configs.append(load_meta(parts_dir))
        finished.update(load_parts(parts_dir))

    for saved in saved_configs:
        try:
            check_compatible(saved, config, CHECKED_SETTINGS, allow_code_change=args.allow_code_change)
        except ValueError as error:
            raise SystemExit(str(error))
    if saved_configs:
        # Keep describing the code that made the saved runs; note the current one if it differs.
        config["git"] = saved_configs[0].get("git")
        if (config["git"] or {}).get("commit") != git["commit"]:
            config["resumed_with_git"] = git

    all_keys = [(n, seed) for n in args.agent_counts for seed in range(args.n_runs)]
    extra = sorted(set(finished) - set(all_keys))
    if extra:
        raise SystemExit(f"The saved runs include {len(extra)} beyond --n-runs={args.n_runs} (e.g. N_A={extra[0][0]}, "
                         f"seed={extra[0][1]}). Writing the results file would drop them; raise --n-runs.")
    if not has_parts(parts_dir):
        save_meta(parts_dir, config)

    # Slowest jobs (largest N_A) first so the pool doesn't end waiting on one long run.
    todo = sorted((k for k in all_keys if k not in finished), key=lambda k: -k[0])

    flow = config["flow"]
    print(f"order flow: {args.flow}" + ("" if flow is None else
          f" (step {flow['step']}, half-width {flow['half_width']:g} around {flow['centre']})"))
    depth = config["entry_depth"]
    print("entry depth: fixed at lambda_0" if depth is None else
          f"entry depth: Eq. 4, lambda(t) = {depth['lambda_0']:g} (1 + |q - 1/2| / {depth['q_rms']:.4f} "
          f"* {depth['c_lambda']:g})")
    trend = config["momentum_traders"]
    print("momentum traders: none" if trend is None else
          f"momentum traders: {trend['fraction']:.0%} of the takers (orders {trend['orders']}, window "
          f"{trend['window']}, scale {trend['scale']:g})")
    kinds = config["agent_types"]
    print("agent types: all the paper's (1 unit every step)" if kinds is None else
          f"agent types: providers {kinds['providers']}, takers {kinds['takers']} (K = orders of K units every K steps)")
    traders = config["value_traders"]
    print("value traders: none" if traders is None else
          f"value traders: {traders['fraction']:.0%} of the takers (true value step {traders['true_value_step']:g}, "
          f"mean shift {traders['spread']:g} ticks)")
    news_settings = config["news"]
    print("news: none" if news_settings is None else
          f"news: chance {news_settings['chance']:g} per step, jumps of {news_settings['jump']:g} "
          f"+- {news_settings['spread']:g} ticks")
    big = config["poisson_trader"]
    print("Poisson trader: none" if big is None else
          f"Poisson trader: chance {big['chance']:g} per step, {big['rate']:g} units per step waited "
          f"(mean order {big['rate'] / big['chance']:.0f} units)")
    print(f"{len(all_keys)} runs ({args.n_runs} per N_A in {tuple(args.agent_counts)}), {args.n_steps:,} steps each, "
          f"{args.workers} workers")
    print(f"code version: {describe(config['git'])}")
    if git["dirty"]:
        print("WARNING: uncommitted changes -- these results won't match any single commit. "
              "Commit first if you want them reproducible.")
    n_already = len(all_keys) - len(todo)
    if n_already:
        print(f"resuming: {n_already} of {len(all_keys)} runs already saved, {len(todo)} to go")

    start = time.perf_counter()
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_one, (n, seed, args.n_steps, args.flow, args.depth_coupling, value, types,
                                                   momentum, news, poisson))
                       for n, seed in todo]
            try:
                for count, future in enumerate(as_completed(futures), n_already + 1):
                    r = future.result()   # re-raises any worker exception here
                    key = (r["n_agents"], r["seed"])
                    save_part(parts_dir, key, r)     # saved immediately, so an interruption loses at most the runs in flight
                    finished[key] = r
                    print(f"[{count}/{len(all_keys)}] N_A={r['n_agents']} seed={r['seed']} done "
                          f"({time.perf_counter() - start:.0f}s elapsed, mean book {r['mean_orders']:.0f} orders"
                          + (f", {r['mid_gaps']} steps with one side empty" if r["mid_gaps"] else "") + ")",
                          flush=True)
            except BaseException:
                # On any error (a failed run, Ctrl+C, output that can't be written), cancel the runs
                # still queued. Otherwise leaving this block waits for ALL of them to finish -- hours at
                # paper scale -- before the error is shown, and their results are discarded anyway.
                # Runs already in progress still finish; runs saved so far are kept for --resume.
                # wait=True matters: leaving the with-block calls shutdown() again without
                # cancel_futures, which would undo the cancellation if it hadn't taken effect yet.
                pool.shutdown(wait=True, cancel_futures=True)
                raise

    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_pickle({"config": {**config, "n_runs": args.n_runs}, "runs": [finished[k] for k in all_keys]}, args.out)
    print(f"saved {args.out} ({time.perf_counter() - start:.0f}s this session)")
    shutil.rmtree(parts_dir)   # everything in it is now in the results file


if __name__ == "__main__":
    main()
