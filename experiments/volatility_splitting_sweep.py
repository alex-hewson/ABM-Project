"""
Volatility providers with splitting takers (docs/volatility_provider/decisions.md, D46): the providers
of the mean entry depth trial (D40) run with the takers that matched the E-mini's trade signs (D42).

    takers       the splitting setup of D42: alpha 1.6, N 1, f 0.85, q(t) off for the other takers
    providers    fixed-depth control, and volatility provider setups 105, 21, 35, 84 of the first
                 trial (`python -m experiments.volatility_sweep list`), as in D40
    lambda_0     100, 10, 7, 5 ticks

That is 5 x 4 = 20 jobs, numbered 0 to 19 (see `list`); 0 to 3 are the controls. Each is N_A = 500,
4 runs of 120,000 steps, the first 20,000 left out, as in the earlier trials, on the per-trade
mid-price (D43).

    python -m experiments.volatility_splitting_sweep list
    python -m experiments.volatility_splitting_sweep run --index 7 --workers 4
    python -m experiments.volatility_splitting_sweep collect

`run` is meant for a cluster job array (cluster/volatility_splitting_sweep.slurm). Results go to
results/volatility_splitting_sweep/; running an index again skips it if it is done. `collect` writes
summary.csv, prints a table per provider setup beside the E-mini, and draws H and the response
function against lag (hurst.png, response.png).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.stylised import KURTOSIS_LAGS, LAGS, PRICE, SIGN_LAGS, stylised_facts
from experiments import placement_sweep as placement
from experiments import run as runner
from experiments import volatility_sweep as first
from experiments.provenance import describe, git_info

LAMBDAS = (100, 10, 7, 5)
SETUPS = (1, 105, 21, 35, 84)          # indices in the first trial's grid; 1 is the fixed-depth control
GRID = list(itertools.product(SETUPS, LAMBDAS))
OUT_DIR = runner.RESULTS_DIR / "volatility_splitting_sweep"
EMINI = first.EMINI
SPLITTING = placement.SPLITTING        # alpha 1.6, N 1, f 0.85 (D42)
REPORT_LAGS = placement.REPORT_LAGS
COLOURS = {100: "#2a78d6", 10: "#1baf7a", 7: "#eb6834", 5: "#e87ba4"}


def setup_label(setup: int) -> str:
    return "fixed depth" if setup == 1 else f"setup {setup}"


def name_of(index: int) -> str:
    setup, lam = GRID[index]
    return f"lam{lam}_{first.name_of(setup)}"


def run_one(task):
    index, seed, n_steps, skip = task
    setup, lam = GRID[index]
    return first.simulate(first.GRID[setup], seed, n_steps, skip, lambda_0=lam, splitting=SPLITTING)


def run_index(index: int, workers: int, n_runs: int, n_steps: int, skip: int, out_dir: Path) -> None:
    out = out_dir / f"{name_of(index)}.pkl"
    if out.exists():
        print(f"{out.name} already done")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    setup, lam = GRID[index]
    print(f"job {index}: {name_of(index)} (lambda_0 = {lam}, splitting takers)", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_one, [(index, seed, n_steps, skip) for seed in range(n_runs)]))
    facts = stylised_facts([seg for seg, _ in results])
    depth = {key: float(np.mean([d[key] for _, d in results])) for key in results[0][1]}
    depth["lambda_max"] = max(d["lambda_max"] for _, d in results)
    depth["lambda_min"] = min(d["lambda_min"] for _, d in results)
    depth["mid_gaps"] = int(sum(d["mid_gaps"] for _, d in results))
    data = {"index": index, "name": name_of(index), "setup": setup, "setup_name": first.name_of(setup),
            "lambda_0": lam, "facts": facts, "depth": depth, "check": first.check(facts),
            "n_runs": n_runs, "n_steps": n_steps, "skip": skip, "git": git_info()}
    with open(out, "wb") as fh:
        pickle.dump(data, fh)
    c = data["check"]
    print(f"{facts['n_trades']:,} trades, {time.perf_counter() - start:.0f}s; mean depth {depth['lambda_mean']:.1f} "
          f"(at the floor {depth['lambda_at_floor']:.0%} of steps); spread {facts['spread']['mean']:.2f}; "
          f"mid moves on {facts['mid_moves']['share_of_trades']:.2%} of trades; "
          f"(a) {c['a_fat_tails_fading']}, (b) {c['b_random_walk']}, (c) {c['c_bounce_only']}")


def row_of(data: dict) -> dict:
    f = data["facts"]
    t, g, r, mm = f[PRICE], f["signs"], f["response"]["per_trade"], f["mid_moves"]
    at = placement.at
    row = {k: data[k] for k in ("index", "name", "setup", "setup_name", "lambda_0")}
    row.update({f"kurtosis_{lag}": t["kurtosis"][lag] for lag in KURTOSIS_LAGS})
    row.update({"H_10": t["hurst"][first.nearest(10)], "H_1000": t["hurst"][first.nearest(1000)],
                "ac1": t["autocorr"][1]["signed"][0], "ac100_lag1": t["autocorr"][100]["signed"][0],
                "sign_1": at(g["autocorr"], SIGN_LAGS, 1), "sign_100": at(g["autocorr"], SIGN_LAGS, 100),
                "sign_gamma": g["gamma"]})
    row.update({f"R_{lag}": at(r, SIGN_LAGS, lag) for lag in REPORT_LAGS})
    row.update({"mid_moves": mm["share_of_trades"], "half_tick": mm["half_tick"], "reversed": mm["reversed"],
                "undone": mm["undone"], "spread": f["spread"]["mean"], "spread_1_tick": f["spread"]["shares"][1],
                "best_size_median": f["best_size"]["quantiles"][50]})
    d = data["depth"]
    row.update({"lambda_mean": d["lambda_mean"], "lambda_min": d["lambda_min"], "lambda_max": d["lambda_max"],
                "lambda_at_floor": d["lambda_at_floor"], "trades_per_step": d["trades_per_step"],
                "mid_gaps": d["mid_gaps"]})
    row.update(first.check(f))
    return row


def collect(out_dir: Path, emini: Path) -> list:
    datas = []
    for index in range(len(GRID)):
        path = out_dir / f"{name_of(index)}.pkl"
        if path.exists():
            with open(path, "rb") as fh:
                datas.append(pickle.load(fh))
    print(f"{len(datas)} of {len(GRID)} jobs finished")
    if not datas:
        raise SystemExit(f"No finished jobs in {out_dir}.")
    rows = [row_of(d) for d in datas]
    with open(out_dir / "summary.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    e = None
    if emini.exists():
        with open(emini, "rb") as fh:
            e = pickle.load(fh)
    at = placement.at
    header = (f"  {'lambda_0':>8} | {'k(100)':>6} {'k(1e3)':>6} {'H(10)':>5} {'H(1e3)':>6} {'ac100':>6} | {'s(1)':>5} | "
              f"{'R(1)':>6} {'R(100)':>6} {'R(1e4)':>6} | {'moves':>6} {'half':>5} {'undone':>6} | {'spread':>6} "
              f"{'1tick':>5} {'queue':>5} | {'depth':>6} {'floor':>5} | a b c")
    if e is not None and "mid_moves" in e:
        t, mm, r = e[PRICE], e["mid_moves"], e["response"]["per_order"]
        print(f"\nE-mini (response and signs per order):\n{header}")
        print(f"  {'E-mini':>8} | {t['kurtosis'][100]:6.2f} {t['kurtosis'][1000]:6.2f} {t['hurst'][first.nearest(10)]:5.2f} "
              f"{t['hurst'][first.nearest(1000)]:6.2f} {t['autocorr'][100]['signed'][0]:+6.2f} | "
              f"{at(e['signs']['orders']['autocorr'], SIGN_LAGS, 1):5.2f} | {at(r, SIGN_LAGS, 1):6.3f} "
              f"{at(r, SIGN_LAGS, 100):6.3f} {at(r, SIGN_LAGS, 10000):6.3f} | {mm['share_of_trades']:6.2%} "
              f"{mm['half_tick']:5.0%} {mm['undone']:6.0%} | {e['spread']['mean']:6.2f} {e['spread']['shares'][1]:5.0%} "
              f"{e['best_size']['quantiles'][50]:5g}")
    for setup in SETUPS:
        mine = [r for r in rows if r["setup"] == setup]
        if not mine:
            continue
        print(f"\n{setup_label(setup)} ({first.name_of(setup)}), splitting takers:\n{header}")
        for r in sorted(mine, key=lambda r: -r["lambda_0"]):
            print(f"  {r['lambda_0']:8d} | {r['kurtosis_100']:6.2f} {r['kurtosis_1000']:6.2f} {r['H_10']:5.2f} {r['H_1000']:6.2f} "
                  f"{r['ac100_lag1']:+6.2f} | {r['sign_1']:5.2f} | {r['R_1']:6.3f} {r['R_100']:6.3f} {r['R_10000']:6.3f} | "
                  f"{r['mid_moves']:6.2%} {r['half_tick']:5.0%} {r['undone']:6.0%} | {r['spread']:6.2f} {r['spread_1_tick']:5.0%} "
                  f"{r['best_size_median']:5g} | {r['lambda_mean']:6.1f} {r['lambda_at_floor']:5.0%} | "
                  + " ".join("y" if r[key] else "-" for key in ("a_fat_tails_fading", "b_random_walk", "c_bounce_only")))
    passes = [r["name"] for r in rows if r["passes"]]
    print(f"\npass all three D38 tests: {', '.join(passes) if passes else 'none'}")

    # H and the response function (divided by its value at lag 100) against lag: one panel per
    # provider setup, one line per lambda_0.
    by = {(d["setup"], d["lambda_0"]): d for d in datas}
    for what, filename in (("hurst", "hurst.png"), ("response", "response.png")):
        fig, axes = plt.subplots(1, len(SETUPS), figsize=(20, 4.6), squeeze=False)
        for j, setup in enumerate(SETUPS):
            ax = axes[0, j]
            for lam in LAMBDAS:
                d = by.get((setup, lam))
                if d is None:
                    continue
                if what == "hurst":
                    ax.plot(LAGS, d["facts"][PRICE]["hurst"], color=COLOURS[lam], lw=1.4, label=f"λ₀ = {lam}")
                else:
                    r = d["facts"]["response"]["per_trade"]
                    ax.plot(SIGN_LAGS, r / at(r, SIGN_LAGS, 100), color=COLOURS[lam], lw=1.4, label=f"λ₀ = {lam}")
            if e is not None:
                if what == "hurst":
                    ax.plot(LAGS, e[PRICE]["hurst"], "k", lw=2.2, label="E-mini")
                elif "response" in e:
                    r = e["response"]["per_order"]
                    ax.plot(SIGN_LAGS, r / at(r, SIGN_LAGS, 100), "k", lw=2.2, label="E-mini (per order)")
            ax.set_xscale("log")
            ax.axhline(0.5 if what == "hurst" else 1.0, color="gray", lw=0.6, ls=":")
            ax.set(xlabel="lag [trades]", ylabel="H (mid-price)" if what == "hurst" else "R(ℓ) / R(100)")
            ax.set_title(f"{setup_label(setup)}\n{first.name_of(setup)}", fontsize=9)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7, frameon=False)
        label = "Hurst exponent" if what == "hurst" else "response function"
        fig.suptitle(f"Volatility providers with splitting takers: {label} (N$_A$ = {first.N_AGENTS}, trade time)",
                     fontsize=11)
        fig.text(0.995, 0.005, "code version: " + describe(datas[0]["git"]), ha="right", va="bottom", fontsize=7, color="gray")
        fig.tight_layout()
        fig.savefig(out_dir / filename, dpi=115)
        plt.close(fig)
    print(f"saved {out_dir / 'summary.csv'}, {out_dir / 'hurst.png'} and {out_dir / 'response.png'}")
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the jobs and their numbers")
    run_cmd = commands.add_parser("run", help="run one job")
    run_cmd.add_argument("--index", type=int, required=True, help=f"0 to {len(GRID) - 1}")
    run_cmd.add_argument("--workers", type=int, required=True, help="processes to use: the CPUs the job was given")
    run_cmd.add_argument("--n-runs", type=int, default=4, help="runs per job (default 4)")
    run_cmd.add_argument("--n-steps", type=int, default=120_000, help="steps per run (default 120,000)")
    run_cmd.add_argument("--skip", type=int, default=20_000, help="steps left out at the start of each run (default 20,000)")
    collect_cmd = commands.add_parser("collect", help="summary tables and figures")
    collect_cmd.add_argument("--emini", type=Path, default=EMINI, help="E-mini statistics to compare with, if present")
    for sub in (run_cmd, collect_cmd):
        sub.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    if args.command == "list":
        for index in range(len(GRID)):
            print(f"{index:3d}  {name_of(index)}")
    elif args.command == "run":
        if not 0 <= args.index < len(GRID):
            parser.error(f"--index must be 0 to {len(GRID) - 1}")
        if args.skip >= args.n_steps:
            parser.error("--skip must be smaller than --n-steps")
        run_index(args.index, args.workers, args.n_runs, args.n_steps, args.skip, args.out_dir)
    else:
        collect(args.out_dir, args.emini)


if __name__ == "__main__":
    main()
