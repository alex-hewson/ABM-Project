"""
Volatility provider trial (docs/volatility_provider/decisions.md, D38, D39): every combination of the
volatility provider's settings, run from the Fig. 4 setup with Eq. 4 replaced, and judged by the
pass/fail check of D38 in trade time, on the mid-price (analysis/stylised.py, D37).

Every combination of:

    measure              std (standard deviation, Leal), abs (mean absolute change, Kaervik)
    k                    5, 10, 20 steps (length of one change)
    W                    50, 100, 200 steps (memory of the recent volatility)
    memory shape         fixed window, fading
    long-run memory      1,000, 5,000, 20,000 steps
    form                 widen, linear (C = 1)

That is 216 combinations, plus two controls: Fig. 4 itself (Eq. 4) and the same takers with a fixed
depth (Fig. 3c); 218 in all, numbered 0 to 217 (see `list`). The takers follow the mean-reverting walk
of Fig. 3c/4 in every one. Each is N_A = 500, 4 runs of 120,000 steps; the first 20,000 steps of each
run are left out of the statistics, while the long-run averages settle (D39).

    python -m experiments.volatility_sweep list
    python -m experiments.volatility_sweep run --index 7 --workers 4
    python -m experiments.volatility_sweep collect

`run` is meant for a cluster job array (cluster/volatility_sweep.slurm). Results go to
results/volatility_sweep/. Running an index again skips it if it is done. `collect` can be run at any
time; it writes summary.csv, prints which combinations pass, and draws the passing ones against the
controls (and the E-mini, if results/emini/emini_stats.pkl is there). The pass/fail check is redone
from the saved statistics every time, so its thresholds (in experiments/trial.py) can be changed
after the runs.
"""

from __future__ import annotations

import dataclasses
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from abm.agents.volatility_provider import VolatilitySettings
from analysis.stylised import KURTOSIS_LAGS, LAGS, PRICE
from experiments.run import RESULTS_DIR
from experiments.trial import (EMINI, N_AGENTS, check, check_line, check_marks, code_version, combine_depth, load_emini,
                               load_jobs, nearest, parse_trial_args, provider_run, run_job, trial_parser, write_csv)

MEASURES = ("std", "abs")
KS = (5, 10, 20)
WINDOWS = (50, 100, 200)
MEMORIES = ("fixed", "fading")
LONG_MEMORIES = (1000, 5000, 20000)
FORMS = ("widen", "linear")
CONTROLS = ("fig4", "fixed_depth")
GRID = list(CONTROLS) + [VolatilitySettings(measure=m, k=k, window=w, memory=s, long_memory=lm, form=f, coupling=1.0)
                         for m, k, w, s, lm, f in itertools.product(MEASURES, KS, WINDOWS, MEMORIES, LONG_MEMORIES, FORMS)]
OUT_DIR = RESULTS_DIR / "volatility_sweep"


def name_of(index: int) -> str:
    g = GRID[index]
    if isinstance(g, str):
        return f"control_{g}"
    return f"{g.measure}_k{g.k}_W{g.window}_{g.memory}_L{g.long_memory}_{g.form}"


def run_one(task):
    """One run of one combination: its trade-time segment, and how the depth behaved."""
    index, seed, n_steps, skip = task
    return provider_run(GRID[index], seed, n_steps, skip)


def run_index(index: int, workers: int, n_runs: int, n_steps: int, skip: int, out_dir: Path) -> None:
    g = GRID[index]
    # The settings are saved as a plain dict (a control as its name), so the file still opens if the
    # VolatilitySettings class moves. Files made before 19 December 2026 hold the object itself.
    settings = g if isinstance(g, str) else dataclasses.asdict(g)
    done = run_job(out_dir / f"{name_of(index)}.pkl", index, run_one, workers, n_runs, n_steps, skip,
                   {"name": name_of(index), "settings": settings}, combine_depth, heading="combination")
    if done is None:
        return
    data, seconds = done
    facts, depth = data["facts"], data["depth"]
    print(f"{facts['n_trades']:,} trades, {seconds:.0f}s; mean depth {depth['lambda_mean']:.0f} ticks; "
          f"{check_line(data)} -> {'PASS' if data['check']['passes'] else 'fail'}")


def setting(g, key: str):
    """One setting of a saved combination: "" for a control, else from the dict (or, in files made
    before 19 December 2026, the VolatilitySettings object)."""
    if isinstance(g, str):
        return ""
    return g[key] if isinstance(g, dict) else getattr(g, key)


def row_of(data: dict) -> dict:
    t, g = data["facts"][PRICE], data["settings"]
    row = {"index": data["index"], "name": data["name"]}
    row.update({key: setting(g, key) for key in ("measure", "k", "window", "memory", "long_memory", "form")})
    row.update({f"kurtosis_{lag}": t["kurtosis"][lag] for lag in KURTOSIS_LAGS})
    row.update({"H_10": t["hurst"][nearest(10)], "H_1000": t["hurst"][nearest(1000)],
                "ac1": t["autocorr"][1]["signed"][0], "ac100_lag1": t["autocorr"][100]["signed"][0],
                "trade_bounce": data["facts"]["trade"]["autocorr"][1]["signed"][0],
                "spread": data["facts"]["spread"]["mean"]})
    row.update(data["depth"])
    row.update(data["check"])
    return row


def collect(out_dir: Path, emini: Path) -> list:
    datas = load_jobs(out_dir, [name_of(i) for i in range(len(GRID))], what="combinations")
    if not datas:
        raise SystemExit(f"No finished combinations in {out_dir}.")
    for d in datas:
        d["check"] = check(d["facts"])      # redone from the saved statistics, so the thresholds can change
    version = code_version(datas)
    rows = [row_of(d) for d in datas]
    write_csv(rows, out_dir / "summary.csv")

    print(f"\n{'combination':42} | {'k(1)':>5} {'k(10)':>5} {'k(100)':>6} {'k(1e3)':>6} | {'H(10)':>5} {'H(1e3)':>6} | "
          f"{'ac1':>6} {'ac100':>6} | {'depth':>5} {'max':>5} | a b c")
    shown = [r for r in rows if r["name"].startswith("control")] + [r for r in rows if r["passes"]]
    for r in shown:
        print(f"{r['name']:42} | {r['kurtosis_1']:5.1f} {r['kurtosis_10']:5.1f} {r['kurtosis_100']:6.1f} "
              f"{r['kurtosis_1000']:6.1f} | {r['H_10']:5.2f} {r['H_1000']:6.2f} | {r['ac1']:+6.2f} {r['ac100_lag1']:+6.2f} | "
              f"{r['lambda_mean']:5.0f} {r['lambda_max']:5.0f} | " + check_marks(r))
    passes = sum(r["passes"] for r in rows)
    print(f"\n{passes} of {len(rows) - sum(r['name'].startswith('control') for r in rows)} combinations pass all three "
          f"(controls shown above for reference).")
    for key, label in (("a_fat_tails_fading", "(a) fat tails fading"), ("b_random_walk", "(b) random walk"),
                       ("c_bounce_only", "(c) bounce only")):
        print(f"  {label}: {sum(r[key] for r in rows if not r['name'].startswith('control'))} pass")

    # Kurtosis and H against lag: the controls, the E-mini if available, and up to 8 passing combinations.
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5))
    curves = []
    e = load_emini(emini)
    if e is not None:
        curves.append(("E-mini (5 and 7 May 2010)", e, "k", 2.0))
    by_name = {d["name"]: d for d in datas}
    for name, colour in (("control_fig4", "C3"), ("control_fixed_depth", "C7")):
        if name in by_name:
            curves.append((name.replace("control_", "control: "), by_name[name]["facts"], colour, 1.5))
    for i, d in enumerate([d for d in datas if d["check"]["passes"]][:8]):
        curves.append((d["name"], d["facts"], f"C{i % 3}", 0.8))
    for label, facts, colour, lw in curves:
        t = facts[PRICE]
        a.plot(KURTOSIS_LAGS, [t["kurtosis"][lag] for lag in KURTOSIS_LAGS], "o-", color=colour, lw=lw, ms=3, label=label)
        b.plot(LAGS, t["hurst"], color=colour, lw=lw, label=label)
    a.axhline(3, color="gray", lw=0.6, ls=":")
    a.set(xscale="log", xlabel="lag [trades]", ylabel="kurtosis of mid-price changes", title="(a) fat tails fading with lag")
    b.axhline(0.5, color="gray", lw=0.6, ls=":")
    b.set(xscale="log", xlabel="lag [trades]", ylabel="H (mid-price)", title="(b) Hurst exponent")
    a.legend(fontsize=6)
    fig.suptitle(f"Volatility provider trial (N$_A$ = {N_AGENTS}, trade time, mid-price): {passes} combinations pass D38", fontsize=11)
    fig.text(0.995, 0.005, "code version: " + version, ha="right", va="bottom", fontsize=7, color="gray")
    fig.tight_layout()
    fig.savefig(out_dir / "summary.png", dpi=120)
    plt.close(fig)
    print(f"saved {out_dir / 'summary.csv'} and {out_dir / 'summary.png'}")
    return rows


def main(argv=None):
    parser, run_cmd, collect_cmd = trial_parser(__doc__, len(GRID), unit="combination")
    args = parse_trial_args(parser, run_cmd, collect_cmd, len(GRID), OUT_DIR, argv)
    if args.command == "list":
        for index in range(len(GRID)):
            g = GRID[index]
            print(f"{index:3d}  {name_of(index):42}  " + (g if isinstance(g, str) else g.describe()))
    elif args.command == "run":
        run_index(args.index, args.workers, args.n_runs, args.n_steps, args.skip, args.out_dir)
    else:
        collect(args.out_dir, args.emini)


if __name__ == "__main__":
    main()
