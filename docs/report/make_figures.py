"""
Figures for the short report (docs/report/report.tex). Run from the project root:

    python docs/report/make_figures.py

  hurst_response.pdf  the Hurst exponent and the response function of the mid-price against lag, for
                      the E-mini and three versions of the model
  signs_lambda.pdf    the sign autocorrelation of trades against lag, and the spread and rho_100
                      against lambda_0, for random and splitting takers with fixed-depth providers
  kurtosis.pdf        the kurtosis of the mid-price change against lag, for the E-mini and the same
                      three versions of the model as hurst_response

It reads stored statistics only (results/placement_sweep/, results/lambda_sweep/,
results/volatility_splitting_sweep/ and results/emini/emini_stats.pkl). The figures folder is
git-ignored, since the figures contain statistics derived from the E-mini data.
"""

import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analysis.stylised import LAGS, PRICE, SIGN_LAGS

RESULTS = ROOT / "results"
OUT = Path(__file__).resolve().parent / "figures"

# (file in results/placement_sweep, label, colour, line style)
MODELS = [
    ("random_preis_lam7", "random takers, Preis", "#8a8a8a", "--"),
    ("split_preis_lam7", "splitters, Preis", "#2a78d6", "-"),
    ("split_bmp_redraw", "splitters, same-side placement", "#eb6834", "-"),
]
RANDOM = ("#8a8a8a", "--")       # random takers, as in hurst_response
SPLIT = ("#2a78d6", "-")         # splitting takers
NOISE = 0.0013                   # about 1/sqrt(number of signs): the noise level of C(l)


def load(path: Path) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def hurst_response(emini: dict) -> None:
    fig, (ax_h, ax_r) = plt.subplots(1, 2, figsize=(6.4, 2.6))
    for name, label, colour, ls in MODELS:
        facts = load(RESULTS / "placement_sweep" / f"{name}.pkl")["facts"]
        ax_h.plot(LAGS, facts[PRICE]["hurst"], ls, color=colour, lw=1.1, label=label)
        ax_r.plot(SIGN_LAGS, facts["response"]["per_trade"], ls, color=colour, lw=1.1)
    ax_h.plot(LAGS, emini[PRICE]["hurst"], color="black", lw=1.6, label="E-mini")
    ax_r.plot(SIGN_LAGS, emini["response"]["per_order"], color="black", lw=1.6)
    ax_h.axhline(0.5, color="gray", lw=0.5, ls=":")
    ax_r.axhline(0.0, color="gray", lw=0.5, ls=":")
    ax_h.set_ylabel(r"$H(\ell)$")
    ax_r.set_ylabel(r"$R(\ell)$ (ticks)")
    for ax in (ax_h, ax_r):
        ax.set_xlabel(r"lag $\ell$ (trades)")
        ax.set_xscale("log")
    handles, labels = ax_h.get_legend_handles_labels()
    ax_r.legend(handles, labels, frameon=False, fontsize=6.5, loc="upper left")
    ax_h.set_title("(a)", loc="left", fontsize=8)
    ax_r.set_title("(b)", loc="left", fontsize=8)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "hurst_response.pdf")
    fig.savefig(OUT / "hurst_response.png", dpi=200)
    plt.close(fig)
    print(f"saved {OUT / 'hurst_response.pdf'}")


def control(folder: str, lam: int) -> dict:
    """Facts of the fixed-depth control at lambda_0 = lam from one of the trials."""
    return load(RESULTS / folder / f"lam{lam}_control_fixed_depth.pkl")["facts"]


def signs_lambda(emini: dict) -> None:
    fig, (ax_c, ax_s, ax_r) = plt.subplots(1, 3, figsize=(6.6, 2.4), gridspec_kw={"width_ratios": [1.25, 1, 1]})

    # (a) Sign autocorrelation on log-log axes. Only positive values can be shown, so the random
    # takers (noise around 0.001) are drawn where positive, and the noise level is marked.
    lags = np.asarray(SIGN_LAGS)
    for name, (colour, ls), label in (("random_preis_lam7", RANDOM, "random takers"),
                                      ("split_preis_lam7", SPLIT, "splitters")):
        c = np.asarray(load(RESULTS / "placement_sweep" / f"{name}.pkl")["facts"]["signs"]["autocorr"])
        ok = c > 0
        ax_c.plot(lags[ok], c[ok], ls, color=colour, lw=1.1, label=label)
    c = np.asarray(emini["signs"]["orders"]["autocorr"])
    ok = c > 0
    ax_c.plot(lags[ok], c[ok], color="black", lw=1.6, label="E-mini")
    ax_c.axhline(NOISE, color="gray", lw=0.5, ls=":")
    ax_c.text(1.2, NOISE * 1.3, "noise level", fontsize=6, color="gray")
    ax_c.set(xscale="log", yscale="log", xlabel=r"lag $\ell$ (orders)", ylabel=r"$C(\ell)$", ylim=(5e-4, 1))
    ax_c.legend(frameon=False, fontsize=6.5, loc="upper right")

    # (b), (c) Spread and rho_100 against lambda_0 for fixed-depth providers. Random takers: the
    # lambda_0 trial (D40, rerun on the per-trade mid-price, D43), with lambda_0 = 100 from the
    # placement trial (same takers, providers and basis). Splitting takers: the control of D46.
    random_lams = [100, 30, 10, 8, 7, 6, 5]
    random = [load(RESULTS / "placement_sweep" / "random_preis_lam100.pkl")["facts"]] + \
             [control("lambda_sweep", lam) for lam in random_lams[1:]]
    split_lams = [100, 10, 7, 5]
    split = [control("volatility_splitting_sweep", lam) for lam in split_lams]
    for lams, facts, (colour, ls), label in ((random_lams, random, RANDOM, "random takers"),
                                            (split_lams, split, SPLIT, "splitters")):
        ax_s.plot(lams, [f["spread"]["mean"] for f in facts], ls, marker="o", ms=3, color=colour, lw=1.1, label=label)
        ax_r.plot(lams, [f[PRICE]["autocorr"][100]["signed"][0] for f in facts], ls, marker="o", ms=3,
                  color=colour, lw=1.1, label=label)
    ax_r.axhline(emini[PRICE]["autocorr"][100]["signed"][0], color="black", lw=1.6, label="E-mini")
    ax_r.axhline(0.0, color="gray", lw=0.5, ls=":")
    ax_s.set(xscale="log", yscale="log", xlabel=r"$\lambda_0$ (ticks)", ylabel="mean spread (ticks)")
    ax_r.set(xscale="log", xlabel=r"$\lambda_0$ (ticks)", ylabel=r"$\rho_{100}$", ylim=(-0.5, 0.05))
    for ax in (ax_s, ax_r):
        ax.set_xticks([5, 10, 30, 100])
        ax.set_xticklabels(["5", "10", "30", "100"])
        ax.minorticks_off()
    for ax, tag in ((ax_c, "(a)"), (ax_s, "(b)"), (ax_r, "(c)")):
        ax.set_title(tag, loc="left", fontsize=8)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(OUT / "signs_lambda.pdf")
    fig.savefig(OUT / "signs_lambda.png", dpi=200)
    plt.close(fig)
    print(f"saved {OUT / 'signs_lambda.pdf'}")


def kurtosis(emini: dict) -> None:
    """Kurtosis of the mid-price change against lag. No legend: the lines are described in the caption
    (department guidelines)."""
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    # Only the lags of test (a) are stored: 1, 10, 100 and 1000 trades.
    for name, label, colour, ls in MODELS:
        k = load(RESULTS / "placement_sweep" / f"{name}.pkl")["facts"][PRICE]["kurtosis"]
        ax.plot(list(k), list(k.values()), ls, marker="o", ms=3, color=colour, lw=1.1, label=label)
    k = emini[PRICE]["kurtosis"]
    ax.plot(list(k), list(k.values()), color="black", marker="o", ms=3.5, lw=1.6, label="E-mini")
    ax.axhline(3.0, color="gray", lw=0.5, ls=":")
    ax.text(1.2, 2.6, "Gaussian", fontsize=6, color="gray")
    ax.set(xscale="log", yscale="log", xlabel=r"lag $\ell$ (trades)", ylabel=r"$\kappa(\ell)$")
    fig.tight_layout()
    fig.savefig(OUT / "kurtosis.pdf")
    fig.savefig(OUT / "kurtosis.png", dpi=200)
    plt.close(fig)
    print(f"saved {OUT / 'kurtosis.pdf'}")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    emini = load(RESULTS / "emini" / "emini_stats.pkl")
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6})
    hurst_response(emini)
    signs_lambda(emini)
    kurtosis(emini)


if __name__ == "__main__":
    main()
