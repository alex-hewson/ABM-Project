"""
Queue dynamics at the best prices (docs/queue_dynamics/decisions.md, D50), measured the same way in the
E-mini and the model (analysis/queue_dynamics.py).

    python -m experiments.queue_dynamics emini PATH_TO_CSV
    python -m experiments.queue_dynamics list
    python -m experiments.queue_dynamics run --index 0 --workers 4
    python -m experiments.queue_dynamics collect

`emini` reads the E-mini file (Time and Sales: trade rows and best-quote rows) on the days and hours of
`stats` (5 and 7 May 2010, 13:30-20:15 UTC), takes every timestamp as one batch, and saves only the
sums of the measures (results/queue_dynamics/emini_queue.pkl), never rows of the data. Quote rows
earlier on a day set the quote in force when the session starts; each day starts afresh. Sizes are in
contracts, divided by the median trade size of 2 contracts. It also checks whether quotes arrive at the
same timestamp as the trades that caused them (analysis/late_quotes.py). They often come later, so a
trade whose side does not change is counted with that side's next change within 100 ms; the measures by
timestamp alone are printed and saved next to it.

The model: two setups, both with the splitting takers of D42 (alpha 1.6, N 1, f 0.85, q(t) off):

    fixed_depth_lam7   the paper's providers at lambda_0 = 7 (shallow queues)
    bmp_redraw         Bouchaud et al. placement, crossing orders drawn again (D45; deep queues)

Each job is 4 runs of 120,000 steps at N_A = 500, measured from step 20,000 by a QuoteTape (every book
event one timestamp), and again with the events grouped in batches of 3 and of 10 (the grouping
check of D50). `run` is meant for a cluster job array (cluster/queue_dynamics.slurm). `collect` prints
the tables and draws the figures (results/queue_dynamics/).
"""

from __future__ import annotations

import argparse
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from abm.agents.placement import PlacementSettings
from abm.measurement_agents import QuoteTape
from analysis.late_quotes import MATCH_WINDOW, LateQuoteCheck, LateQuoteMatcher, print_check
from analysis.queue_dynamics import BIN_LOWER, QueueMeter, RowBatcher, combine, measures
from experiments.provenance import git_info
from experiments.run import RESULTS_DIR
from experiments.trial import SPLITTING_D42, code_version, load_jobs, run_market

OUT_DIR = RESULTS_DIR / "queue_dynamics"
EMINI_OUT = OUT_DIR / "emini_queue.pkl"
EMINI_UNIT = 2.0                      # the E-mini's median trade size, in contracts (inspect)
GROUPS = (1, 3, 10)                   # events per batch in the model: 1, and the grouping check
SETUPS = {
    "fixed_depth_lam7": dict(providers="fixed_depth", lambda_0=7),
    "bmp_redraw": dict(providers=PlacementSettings(rule="bmp", crossing="redraw")),
}
NAMES = list(SETUPS)
LABELS = {"fixed_depth_lam7": "fixed depth, lambda_0 = 7", "bmp_redraw": "Bouchaud et al. placement"}
COLOURS = {"emini": "black", "fixed_depth_lam7": "#2a78d6", "bmp_redraw": "#eb6834"}
STYLES = {1: "-", 3: "--", 10: ":"}


# --------------------------------------------------------------------------------------------------- #
# The E-mini
# --------------------------------------------------------------------------------------------------- #

def emini_summary(path: Path, max_rows: Optional[int] = None, ric: Optional[str] = None) -> Tuple[dict, dict, dict]:
    """The sums for the E-mini file, over all the days: the D50 measures with late quotes matched to their
    trades, the same by timestamp alone, and the late-quote check."""
    import pandas as pd                  # imported here: the cluster, which runs only the model, has no pandas
    from experiments import emini
    days, session = emini.DAYS, emini.SESSION
    meter, by_timestamp = QueueMeter(unit=EMINI_UNIT), QueueMeter(unit=EMINI_UNIT)
    late = LateQuoteCheck(unit=EMINI_UNIT)
    batcher = RowBatcher(LateQuoteMatcher(meter), by_timestamp, late)
    day_now = None
    contracts = set()
    for chunk in emini.read_chunks(path, max_rows):
        if ric is None:
            contracts.update(chunk["#RIC"].unique())
            if len(contracts) > 1:
                raise SystemExit(f"The file holds more than one contract ({', '.join(sorted(contracts))}); "
                                 f"choose one with --ric.")
        else:
            chunk = chunk[chunk["#RIC"] == ric]
        chunk = chunk[chunk["Type"].isin(["Quote", "Trade"])]
        if chunk.empty:
            continue
        times = pd.to_datetime(chunk["Date-Time"], format="ISO8601", utc=True).dt.as_unit("ns")
        day = times.dt.strftime("%Y-%m-%d").to_numpy()
        clock = times.dt.strftime("%H:%M").to_numpy()
        on_day = np.isin(day, days)
        before = on_day & (clock < session[0])
        within = on_day & (clock >= session[0]) & (clock < session[1])
        keys = times.astype("int64").to_numpy()
        is_quote = (chunk["Type"] == "Quote").to_numpy()
        price = chunk["Price"].to_numpy() / emini.TICK
        volume = chunk["Volume"].to_numpy()
        bid, ask = chunk["Bid Price"].to_numpy() / emini.TICK, chunk["Ask Price"].to_numpy() / emini.TICK
        bid_size, ask_size = chunk["Bid Size"].to_numpy(), chunk["Ask Size"].to_numpy()
        for i in np.flatnonzero(before | within):
            if day[i] != day_now:                       # a new day: nothing carries over
                batcher.end_segment()
                day_now = day[i]
            if is_quote[i]:
                quote = (round(bid[i]), bid_size[i], round(ask[i]), ask_size[i]) \
                    if not np.isnan(bid[i] + ask[i]) else (np.nan, bid_size[i], np.nan, ask_size[i])
                if within[i]:
                    batcher.quote(keys[i], quote)
                else:
                    batcher.set_state(quote)            # before the session: the quote in force at the start
            elif within[i] and not np.isnan(price[i]):
                batcher.trade(keys[i], round(price[i]), volume[i])
    batcher.end_segment()
    return meter.summary(), by_timestamp.summary(), late.summary()


# --------------------------------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------------------------------- #

def run_one(task):
    """One run of one setup: the tape's sums for every group of events."""
    index, seed, n_steps, skip = task
    tape = QuoteTape(groups=GROUPS, start_step=skip)
    r = run_market(seed, n_steps, flow=None, splitting=SPLITTING_D42, queue_tape=tape, **SETUPS[NAMES[index]])
    return r.queue_dynamics


def run_index(index: int, workers: int, n_runs: int, n_steps: int, skip: int, out_dir: Path) -> None:
    name = NAMES[index]
    out = out_dir / f"{name}.pkl"
    if out.exists():
        print(f"{out.name} already done")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"job {index}: {name}", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(run_one, [(index, seed, n_steps, skip) for seed in range(n_runs)]))
    sums = {k: combine(run[k] for run in runs) for k in GROUPS}
    data = {"index": index, "name": name, "sums": sums, "n_runs": n_runs, "n_steps": n_steps, "skip": skip,
            "git": git_info()}
    with open(out, "wb") as f:
        pickle.dump(data, f)
    m = measures(sums[1])
    print(f"done in {time.perf_counter() - start:.0f}s: {m['scalars']['trades']:,} trades, "
          f"{m['batches_per_trade']:.2f} batches touching a best queue per trade")


# --------------------------------------------------------------------------------------------------- #
# Tables and figures
# --------------------------------------------------------------------------------------------------- #

SCALAR_ROWS = [
    ("batches touching a best queue, per trade", "batches_per_trade", "{:.2f}"),
    ("quote changes per trade", "quote_changes_per_trade", "{:.2f}"),
    ("trades per batch with a trade", "trades_per_market_order", "{:.2f}"),
    ("units added (net limit orders) per trade", "added_per_trade", "{:.2f}"),
    ("units cancelled (net) per trade", "cancelled_per_trade", "{:.2f}"),
    ("units traded at the best per trade", "traded_at_best_per_trade", "{:.2f}"),
    ("mid-price moves per trade", "mid_moves_per_trade", "{:.4f}"),
    ("price moves that empty a queue", "share_emptied", "{:.0%}"),
    ("units in emptied queues cancelled, not traded", "emptied_cancelled", "{:.0%}"),
    ("emptied queues refilled at the old price next", "refilled", "{:.0%}"),
    ("trades away from the best quote", "share_trades_off_best", "{:.1%}"),
]


def print_tables(series: dict) -> None:
    """series: label -> measures. One table of single numbers, then one per measure against V."""
    labels = list(series)
    width = max(len(label) for label in labels)
    print("\nper trade and at price moves (V in median trade sizes):")
    print(f"  {'':46}" + "".join(f"{label[:22]:>24}" for label in labels))
    for text, key, fmt in SCALAR_ROWS:
        print(f"  {text:46}" + "".join(f"{fmt.format(series[l][key]):>24}" for l in labels))
    for key, text in (("pi_M", "share with a market order, pi_M(V)"), ("pi_L", "share with net limit orders, pi_L(V)"),
                      ("pi_C", "share with net cancellations, pi_C(V)"), ("pi_E", "share in which the queue emptied, pi_E(V)"),
                      ("F", "drift F(V) = <dV | V>"), ("D", "swing D(V) = 1/2 <dV^2 | V>")):
        print(f"\n{text}:")
        print(f"  {'V from':>{width}}" + "".join(f"{v:>8g}" for v in BIN_LOWER))
        for label in labels:
            values = series[label][key]
            print(f"  {label:>{width}}" + "".join("       -" if np.isnan(x) else f"{x:8.3g}" for x in values))


def draw(series: dict, styles: dict, out: Path, version: str) -> None:
    """Six panels: pi_M, pi_L, pi_C and pi_E, F, D against V; the chance the next mid-price move is up
    against the imbalance."""
    x = np.where(BIN_LOWER == 0, 0.5, BIN_LOWER * np.sqrt(2))       # the middle of each doubling bin
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    panels = [("pi_M", "share with a market order π_M"), ("pi_L", "share with net limit orders π_L"),
              ("pi_C", "share with net cancellations π_C"), ("F", "drift F(V) = ⟨ΔV | V⟩"),
              ("D", "swing D(V) = ½⟨ΔV² | V⟩")]
    for ax, (key, title) in zip(axes.flat, panels):
        for label, m in series.items():
            colour, ls = styles[label]
            ax.plot(x, m[key], ls, color=colour, lw=1.6, marker="o", ms=3, label=label.replace("lambda_0", "λ₀"))
        ax.set_xscale("log")
        if key == "D":
            ax.set_yscale("log")
        if key == "F":
            ax.set_yscale("symlog", linthresh=0.1)      # linear within 0.1 of zero, else the largest bin hides the rest
            ax.axhline(0, color="gray", lw=0.6, ls=":")
        ax.set(xlabel="V, queue at the best price [median trade sizes]", title=title)
    ax = axes.flat[5]
    for label, m in series.items():
        colour, ls = styles[label]
        ax.plot(m["imbalance_mid"], m["p_up"], ls, color=colour, lw=1.6, marker="o", ms=3, label=label)
    ax.axhline(0.5, color="gray", lw=0.6, ls=":")
    ax.set(xlabel="imbalance (V_bid − V_ask)/(V_bid + V_ask)", title="chance the next mid-price move is up", ylim=(0, 1))
    fig.suptitle("Queues at the best prices: E-mini and model (solid: every event one batch; dashed: 3; dotted: 10)",
                 fontsize=11)
    fig.text(0.995, 0.005, "code version: " + version, ha="right", va="bottom", fontsize=7, color="gray")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False, handlelength=4)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out, dpi=115)
    plt.close(fig)


def collect(out_dir: Path, emini_path: Path) -> dict:
    datas = load_jobs(out_dir, NAMES)
    series, styles = {}, {}
    if emini_path.exists():
        with open(emini_path, "rb") as f:
            e = pickle.load(f)
        series["E-mini"] = measures(e["sums"])
        styles["E-mini"] = (COLOURS["emini"], "-")
    else:
        print(f"no E-mini results at {emini_path} (run `python -m experiments.queue_dynamics emini PATH`)")
    for d in datas:
        for k in GROUPS:
            label = LABELS[d["name"]] + ("" if k == 1 else f", {k} events per batch")
            series[label] = measures(d["sums"][k])
            styles[label] = (COLOURS[d["name"]], STYLES[k])
    if not series:
        raise SystemExit(f"Nothing to collect in {out_dir}.")
    print_tables(series)
    version = code_version(datas) if datas else "E-mini only"
    out_dir.mkdir(parents=True, exist_ok=True)
    draw(series, styles, out_dir / "queue_dynamics.png", version)
    one = {label: m for label, m in series.items() if "events per batch" not in label}
    draw(one, {label: styles[label] for label in one}, out_dir / "queue_dynamics_events.png", version)
    print(f"saved {out_dir / 'queue_dynamics.png'} and {out_dir / 'queue_dynamics_events.png'}")
    return series


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    e_cmd = commands.add_parser("emini", help="measure the E-mini file (saves sums only)")
    e_cmd.add_argument("path", type=Path)
    e_cmd.add_argument("--out", type=Path, default=EMINI_OUT)
    e_cmd.add_argument("--ric", default=None, help="the contract to use, if the file holds more than one")
    e_cmd.add_argument("--max-rows", type=int, default=None, help="read only the first rows (for a quick check)")
    commands.add_parser("list", help="show the model jobs and their numbers")
    run_cmd = commands.add_parser("run", help="run one model job")
    run_cmd.add_argument("--index", type=int, required=True, help=f"0 to {len(NAMES) - 1}")
    run_cmd.add_argument("--workers", type=int, required=True, help="processes to use: the CPUs the job was given")
    run_cmd.add_argument("--n-runs", type=int, default=4, help="runs per job (default 4)")
    run_cmd.add_argument("--n-steps", type=int, default=120_000, help="steps per run (default 120,000)")
    run_cmd.add_argument("--skip", type=int, default=20_000, help="steps before the tape starts (default 20,000)")
    c_cmd = commands.add_parser("collect", help="tables and figures")
    c_cmd.add_argument("--emini", type=Path, default=EMINI_OUT, help="E-mini sums from the emini command")
    for sub in (run_cmd, c_cmd):
        sub.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    if args.command == "emini":
        from experiments import emini    # needs pandas, see emini_summary
        start = time.perf_counter()
        sums, by_timestamp, late = emini_summary(args.path, max_rows=args.max_rows, ric=args.ric)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "wb") as f:
            pickle.dump({"sums": sums, "sums_by_timestamp": by_timestamp, "late_quotes": late,
                         "match_window_ns": MATCH_WINDOW, "days": list(emini.DAYS), "session": list(emini.SESSION),
                         "unit": EMINI_UNIT, "git": git_info()}, f)
        print(f"read in {time.perf_counter() - start:.0f}s; saved {args.out}")
        print_tables({"E-mini": measures(sums), "E-mini by timestamp": measures(by_timestamp)})
        print_check(late)
    elif args.command == "list":
        for index, name in enumerate(NAMES):
            print(f"{index:3d}  {name}")
    elif args.command == "run":
        if not 0 <= args.index < len(NAMES):
            parser.error(f"--index must be 0 to {len(NAMES) - 1}")
        if args.skip >= args.n_steps:
            parser.error("--skip must be smaller than --n-steps")
        run_index(args.index, args.workers, args.n_runs, args.n_steps, args.skip, args.out_dir)
    else:
        collect(args.out_dir, args.emini)


if __name__ == "__main__":
    main()
