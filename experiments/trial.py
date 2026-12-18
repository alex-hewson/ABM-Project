"""
Shared parts of the Phase 2 trials (D39-D46) and of the model markets compared with the E-mini
(emini_compare.py). Each trial file keeps only what is its own: its grid of jobs, their names, the
columns of its table and its figures.

    run_market        one run of a model market, recorded for statistics in trade time
    provider_run      one run of a provider setup (D39, D40, D46), with how the mean entry depth behaved
    check             the three D38 tests
    nearest, at       look up a lag in the stored lag arrays
    run_job           run one job's seeds in parallel, pool them, save the statistics (never the series)
    load_jobs         the finished jobs of a trial
    code_version      the commit the jobs were made with, with a warning if they differ
    write_csv, load_emini
    trial_parser      the list / run / collect command line every trial shares

Saved jobs hold plain numbers, text, lists, dicts and arrays only, so they still open after the code
is moved around.
"""

from __future__ import annotations

import argparse
import csv
import pickle
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import numpy as np

from abm.agents.order_splitting import SplittingSettings
from abm.agents.placement import PlacementSettings
from abm.agents.volatility_provider import VolatilitySettings
from abm.simulation import SimulationResult, run_simulation
from analysis.stylised import LAGS, PRICE, stylised_facts
from experiments.common import trade_segment
from experiments.provenance import describe, git_info
from experiments.run import PARAMS, RESULTS_DIR, make_flow

N_AGENTS = 500
EMINI = RESULTS_DIR / "emini" / "emini_stats.pkl"
# The splitting takers that matched the E-mini's trade signs best (D42): alpha 1.6, N 1, f 0.85, q(t) off
# for the other takers. Used by the placement trial (D45) and by D46.
SPLITTING_D42 = SplittingSettings(share=0.85, n_hidden=1, alpha=1.6)
REPORT_LAGS = (1, 10, 100, 1000, 10000)      # lags at which trials report the response function


# --------------------------------------------------------------------------------------------------- #
# Model markets
# --------------------------------------------------------------------------------------------------- #

def run_market(seed: int, n_steps: int, *, providers="fixed_depth", lambda_0: float = PARAMS["lambda_"],
               flow: Optional[str] = "mean-reverting", splitting: Optional[SplittingSettings] = None,
               **more) -> SimulationResult:
    """One run of a model market with N_A = 500 and the paper's rates, recording what the statistics
    in trade time need (the sides of the book every step, and every trade).

    providers    "fixed_depth" (the paper's, mean entry depth lambda_0), "fig4" (Eq. 4 with C = 10;
                 needs q(t)), a VolatilitySettings (D39) or a PlacementSettings (D45)
    flow         the takers' buy probability q(t): "mean-reverting" (Fig. 3c and 4) or "bounded", or
                 None for q fixed at 1/2
    splitting    SplittingSettings: a share of the takers are splitters (D42)
    more         any other argument of run_simulation (e.g. value or momentum traders)
    """
    taker_flow = make_flow(flow or "symmetric")                 # a fresh walk for every run
    if providers == "fig4":
        if taker_flow is None:
            raise ValueError("the Fig. 4 control needs q(t), which is off with these takers")
        extra = dict(depth_coupling=10.0, q_rms=taker_flow.stationary_rms)
    elif providers == "fixed_depth":
        extra = {}
    elif isinstance(providers, VolatilitySettings):
        extra = dict(volatility=providers)
    elif isinstance(providers, PlacementSettings):
        extra = dict(placement=providers)
    else:
        raise ValueError(f"unknown providers {providers!r}")
    return run_simulation(n_agents=N_AGENTS, n_steps=n_steps, seed=seed, keep_trades=False, record_sides=True,
                          record_trades=True, taker_flow=taker_flow, splitting=splitting,
                          **extra, **{**PARAMS, "lambda_": lambda_0}, **more)


def provider_run(providers, seed: int, n_steps: int, skip: int, lambda_0: float = PARAMS["lambda_"],
                 splitting: Optional[SplittingSettings] = None):
    """One run of a provider setup (a grid entry of the volatility provider trial: "fig4",
    "fixed_depth" or a VolatilitySettings) with mean entry depth lambda_0: its trade-time segment, and
    how the depth behaved. The takers follow the mean-reverting walk (D39, D40); with splitting, a
    share of them are splitters and the others have q(t) off, as in the best splitting setup (D46)."""
    r = run_market(seed, n_steps, providers=providers, lambda_0=lambda_0,
                   flow=None if splitting is not None else "mean-reverting", splitting=splitting)
    lam = r.lambda_series[skip:] if len(r.lambda_series) else np.full(n_steps - skip, float(lambda_0))
    depth = {"lambda_mean": float(lam.mean()), "lambda_min": float(lam.min()), "lambda_max": float(lam.max()),
             "lambda_over_2x": float(np.mean(lam > 2 * lambda_0)),
             "mid_gaps": int(sum(m is None for m in r.mid_price_series))}
    if splitting is not None:
        depth["trades_per_step"] = len(r.trade_prices) / n_steps
        # Share of steps (after the skip) with the mean depth at the 1-tick floor: a frozen book (D40).
        depth["lambda_at_floor"] = float(np.mean(lam <= 1.0))
    return trade_segment(r, skip), depth


def combine_depth(depths: Sequence[dict], sum_gaps: bool = False) -> dict:
    """The depth of a provider job's runs together: means, with the overall largest and smallest depth.
    sum_gaps adds up the steps with one side empty instead of averaging them (D46)."""
    depth = {key: float(np.mean([d[key] for d in depths])) for key in depths[0]}
    depth["lambda_max"] = max(d["lambda_max"] for d in depths)
    depth["lambda_min"] = min(d["lambda_min"] for d in depths)
    if sum_gaps:
        depth["mid_gaps"] = int(sum(d["mid_gaps"] for d in depths))
    return {"depth": depth}


# --------------------------------------------------------------------------------------------------- #
# The D38 check
# --------------------------------------------------------------------------------------------------- #

# The D38 pass/fail check, judged by shape. The numbers below turn "by shape" into a test that can be
# applied the same way to every combination; they are rough on purpose (D38).
FAT_TAILS_SHORT = 3.5          # (a) kurtosis at 1 or 10 trades above this: clearly fatter than normal (3)
NEAR_NORMAL = (2.5, 4.0)       # (a) kurtosis at 100 or 1,000 trades inside this: close to normal
RANDOM_WALK_H = (0.4, 0.6)     # (b) H at about 1,000 trades inside this
NO_CORRELATION = 0.1           # (c) |autocorrelation of 100-trade changes| at lags 1-5 below this


def nearest(lag: int) -> int:
    """Position in LAGS (analysis/stylised.py) of the lag closest to `lag`."""
    return int(np.argmin(np.abs(LAGS - lag)))


def at(values, lags, lag) -> float:
    """The value at exactly `lag` in an array stored against `lags`."""
    return float(values[list(lags).index(lag)])


def check(facts: dict) -> dict:
    """The three D38 tests, each True or False, and whether all pass. They use the mid-price (D37)."""
    t = facts[PRICE]
    k = t["kurtosis"]
    short, long_ = max(k[1], k[10]), (k[100], k[1000])
    fat_fading = (short > FAT_TAILS_SHORT and k[100] < short and k[1000] < short
                  and any(NEAR_NORMAL[0] <= x <= NEAR_NORMAL[1] for x in long_))
    h10, h1000 = t["hurst"][nearest(10)], t["hurst"][nearest(1000)]
    random_walk = bool(RANDOM_WALK_H[0] <= h1000 <= RANDOM_WALK_H[1] and h1000 > h10)
    signed = t["autocorr"][100]["signed"][:5]
    bounce_only = bool(t["autocorr"][1]["signed"][0] < 0 and np.all(np.abs(signed) < NO_CORRELATION))
    return {"a_fat_tails_fading": bool(fat_fading), "b_random_walk": random_walk, "c_bounce_only": bounce_only,
            "passes": bool(fat_fading and random_walk and bounce_only)}


def check_marks(row: dict) -> str:
    """'y' or '-' for each of the three tests, for the printed tables."""
    return " ".join("y" if row[key] else "-" for key in ("a_fat_tails_fading", "b_random_walk", "c_bounce_only"))


# --------------------------------------------------------------------------------------------------- #
# Running a job and collecting a trial
# --------------------------------------------------------------------------------------------------- #

def run_job(out: Path, index: int, run_one: Callable, workers: int, n_runs: int, n_steps: int, skip: int,
            fields: dict, combine: Callable[[List[dict]], dict], heading: str = "job"):
    """One job of a trial: run_one((index, seed, n_steps, skip)) for seeds 0 to n_runs - 1 in parallel,
    each giving (trade-time segment, dict of extra numbers); the segments are pooled into one set of
    statistics and the extras combined with `combine`. Saved to `out` with the D38 check and the code
    version. Returns (saved data, seconds taken), or None if `out` already exists (the job is done)."""
    if out.exists():
        print(f"{out.name} already done")
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{heading} {index}: {fields.get('name', '')}", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_one, [(index, seed, n_steps, skip) for seed in range(n_runs)]))
    facts = stylised_facts([segment for segment, _ in results])
    data = {"index": index, **fields, "facts": facts, **combine([extra for _, extra in results]),
            "check": check(facts), "n_runs": n_runs, "n_steps": n_steps, "skip": skip, "git": git_info()}
    with open(out, "wb") as f:
        pickle.dump(data, f)
    return data, time.perf_counter() - start


def check_line(data: dict) -> str:
    c = data["check"]
    return f"(a) {c['a_fat_tails_fading']}, (b) {c['b_random_walk']}, (c) {c['c_bounce_only']}"


def load_jobs(out_dir: Path, names: Sequence[str], what: str = "jobs") -> list:
    """Every finished job of a trial, in grid order."""
    datas = []
    for name in names:
        path = out_dir / f"{name}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                datas.append(pickle.load(f))
    print(f"{len(datas)} of {len(names)} {what} finished")
    return datas


def code_version(datas: Sequence[dict]) -> str:
    """The code version the jobs were made with, for the figures. Warns if they were not all made with
    one commit and no uncommitted changes: a table mixing code versions is not one experiment."""
    versions = Counter(((d.get("git") or {}).get("commit"), (d.get("git") or {}).get("dirty")) for d in datas)
    if len(versions) == 1 and not next(iter(versions))[1]:
        return describe(datas[0]["git"])
    lines = [f"  {n} job{'s' if n != 1 else ''}: {(commit or 'unknown')[:7]}" + (" + uncommitted changes" if dirty else "")
             for (commit, dirty), n in versions.most_common()]
    print("WARNING: these jobs were not all made with one commit and no uncommitted changes:\n" + "\n".join(lines))
    return "mixed: " + ", ".join(line.strip() for line in lines)


def write_csv(rows: Sequence[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_emini(path: Path) -> Optional[dict]:
    """The E-mini statistics (experiments/emini.py stats), or None if they are not there."""
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def trial_parser(doc: str, n_jobs: int, unit: str = "job"):
    """The command line every trial shares: `list`, `run --index i --workers w` and `collect`.
    Returns (parser, run command, collect command), so a trial can add options of its own."""
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help=f"show the {unit}s and their numbers")
    run_cmd = commands.add_parser("run", help=f"run one {unit}")
    run_cmd.add_argument("--index", type=int, required=True, help=f"0 to {n_jobs - 1}")
    run_cmd.add_argument("--workers", type=int, required=True, help="processes to use: the CPUs the job was given")
    run_cmd.add_argument("--n-runs", type=int, default=4, help=f"runs per {unit} (default 4)")
    run_cmd.add_argument("--n-steps", type=int, default=120_000, help="steps per run (default 120,000)")
    run_cmd.add_argument("--skip", type=int, default=20_000, help="steps left out at the start of each run (default 20,000)")
    collect_cmd = commands.add_parser("collect", help="summary table and figures")
    collect_cmd.add_argument("--emini", type=Path, default=EMINI, help="E-mini statistics to compare with, if present")
    return parser, run_cmd, collect_cmd


def parse_trial_args(parser, run_cmd, collect_cmd, n_jobs: int, out_dir: Path, argv=None):
    """Adds --out-dir to run and collect, parses, and checks the run options."""
    for sub in (run_cmd, collect_cmd):
        sub.add_argument("--out-dir", type=Path, default=out_dir)
    args = parser.parse_args(argv)
    if args.command == "run":
        if not 0 <= args.index < n_jobs:
            parser.error(f"--index must be 0 to {n_jobs - 1}")
        if args.skip >= args.n_steps:
            parser.error("--skip must be smaller than --n-steps")
    return args
