"""
Tests for the trial of volatility providers with splitting takers
(experiments/volatility_splitting_sweep.py; docs/volatility_provider/decisions.md, D46). Run with:
python -m tests.test_volatility_splitting   (from the project root)
"""

import contextlib
import io
import tempfile
from pathlib import Path

from abm.agents.order_splitting import SplittingSettings
from experiments import volatility_splitting_sweep as sweep
from experiments import volatility_sweep as first
from experiments.trial import provider_run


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


def test_grid():
    check("5 provider setups x 4 values of lambda_0 = 20 jobs", len(sweep.GRID) == 20)
    check("the providers are D40's control and four setups", sweep.SETUPS == (1, 105, 21, 35, 84))
    check("lambda_0 = 100, 10, 7 and 5", sweep.LAMBDAS == (100, 10, 7, 5))
    check("the controls come first", all(sweep.GRID[i][0] == 1 for i in range(4))
          and sweep.name_of(0) == "lam100_control_fixed_depth")
    check("every job has its own name", len({sweep.name_of(i) for i in range(20)}) == 20)
    check("the takers are D42's best splitting setup",
          sweep.SPLITTING == SplittingSettings(share=0.85, n_hidden=1, alpha=1.6))


def test_simulate_with_splitting():
    kw = dict(seed=0, n_steps=1500, skip=500)
    plain_seg, plain = provider_run(first.GRID[84], lambda_0=10, **kw)
    again_seg, again = provider_run(first.GRID[84], lambda_0=10, splitting=None, **kw)
    check("without splitting a run is as before",
          plain == again and (plain_seg["mid"] == again_seg["mid"]).all())
    seg, depth = provider_run(first.GRID[84], lambda_0=10, splitting=sweep.SPLITTING, **kw)
    check("with splitting the run differs", len(seg["mid"]) != len(plain_seg["mid"])
          or not (seg["mid"] == plain_seg["mid"]).all())
    check(f"the volatility providers still set the depth ({depth['lambda_mean']:.1f}, outward only so at least 10)",
          10 <= depth["lambda_mean"] < 100)
    check(f"about 12.5 trades per step ({depth['trades_per_step']:.1f})", 10 < depth["trades_per_step"] < 15)
    check("the share of steps at the depth floor is reported", 0 <= depth["lambda_at_floor"] <= 1)
    check("the Fig. 4 control cannot be combined with splitting (it needs q(t))",
          raises_value_error(lambda: provider_run("fig4", lambda_0=10, splitting=sweep.SPLITTING, **kw)))


def test_run_and_collect():
    with tempfile.TemporaryDirectory() as tmp:
        tiny = ["--n-runs", "1", "--n-steps", "2500", "--skip", "500", "--workers", "1", "--out-dir", tmp]
        with contextlib.redirect_stdout(io.StringIO()):
            for index in (1, 18):
                sweep.main(["run", "--index", str(index), *tiny])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            sweep.main(["collect", "--out-dir", tmp, "--emini", str(Path(tmp) / "none.pkl")])
        check("collect works on a partly finished trial", "2 of 20" in out.getvalue())
        check("it writes the table and both figures",
              all((Path(tmp) / f).exists() for f in ("summary.csv", "hurst.png", "response.png")))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("\nAll tests passed.")
