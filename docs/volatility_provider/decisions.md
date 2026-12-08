# Decisions: volatility provider

Decisions for the part of the project that trials agents one at a time, starting with providers that
react to recent volatility (branch `volatility-provider`; D46 on branch `volatility-splitting`).
Earlier decisions (D1–D37) are in `docs/decisions.md`; numbers carry on from there, so every D
number stays unique. D41–D44 are in `docs/takers/decisions.md` and D45 in `docs/providers/decisions.md`.

**[Assumed]** = own choice · **[Checked]** = verified against theory or tests · **[Open]** = not yet decided.

---

**D38. Trial agents one at a time, starting from the Fig. 4 setup. [Assumed]**
Follows the project aim of 17 November 2026 (`project_plan.md`, Phase 2): a model that is normal
almost all the time but very rarely produces a flash crash from within. The first step is a stable
model that matches the stylised facts, with no crash needed.
- **Starting point:** the Preis Fig. 4 model (mean-reverting order flow with volatility-coupled entry
  depth, Eq. 4, D21). It is the only version so far with fat tails and volatility clustering: in trade
  time, on the mid-price (D37), the kurtosis of 100-trade changes is 8.9 (2.9 for the paper's Fig. 2
  agents) and the autocorrelation of the size of 100-trade changes is +0.42 at lag 1 and +0.28 at
  lag 10 (+0.05 and 0.00 for Fig. 2). Its weak points: the spread is about 200 ticks (E-mini: 1), and its stylised
  facts come from a hidden quantity, the takers' buy probability q(t), which no trader can see.
- **One agent at a time.** Each new kind of agent is added to the starting point on its own and kept
  only if the model keeps or gains stylised facts when checked against the E-mini data (D37);
  otherwise it is thrown out. The next agent is not started until this is settled.
- **Theory first.** The reasoning behind each agent and the meaning of each of its parameters are
  checked and agreed before the agent is implemented.
- **Decided: pass/fail by shape, as a crude first cut of very bad setups.** A setup passes if, in trade
  time and on the mid-price (D37), it shows all three of:
  - **(a) fat tails that fade with lag:** kurtosis of the price changes above 3 at short lags (1–10
    trades), falling as the lag grows, and close to 3 by 100–1,000 trades. E-mini: 60.9, 8.6, 3.5 and
    2.9 at 1, 10, 100 and 1,000 trades (aggregational Gaussianity). At 1–10 trades most of this comes
    from how rarely the mid-price moves, not from large moves: the E-mini's mid-price is unchanged
    over 98% of trades, and a change that is zero most of the time and ±1 tick with chance p has
    kurtosis 1/p (here about 42) with no large moves at all.
  - **(b) a random walk at long lags:** H rising towards 0.5 and close to it beyond a few hundred
    trades. E-mini: 0.41 at 10 trades, 0.51 at 1,000.
  - **(c) a bounce and nothing else:** negative autocorrelation of trade-to-trade changes at lag 1
    (E-mini −0.06; the trade price's bid-ask bounce, −0.32, is not part of the test), and the
    autocorrelation of 100-trade changes close to zero (E-mini −0.01 to +0.01 at lags 1–5).

  The first version of these tests, and of the trial results (D39), used the trade price by mistake;
  both were redone on the mid-price on 20 November 2026 (D37).

  Judged by shape, not by distance from the E-mini numbers: the E-mini statistics come from two days
  in a stressed week next to the flash crash (5 and 7 May 2010), so they are rough targets. Closer
  matching comes later.

  Left out for now:
  - **volatility clustering:** in trade time it is almost absent in the E-mini (−0.02 at lag 1, +0.04
    at lag 10 for the size of 100-trade changes), because counting time in trades removes most of it;
    it needs a clock-time comparison to be judged fairly.
  - **spread and depth:** far from the E-mini in every version of the model (Fig. 4: spread 207 ticks
    against 1; median trade ÷ size at the best price 1.0 against 0.012), but set mainly by λ₀, which
    the volatility provider does not change (D39).

  The starting point itself fails all three: Fig. 4's kurtosis does not come down to 3 (150, 16, 8.9
  and 8.0 at 1, 10, 100 and 1,000 trades), its H is 0.47 at both 10 and 1,000 trades, and its
  100-trade changes have an autocorrelation of −0.31 at lag 1.
- **How "by shape" is tested** (`experiments/volatility_sweep.py`), so that every combination is judged
  the same way. These numbers are rough on purpose:
  - (a) kurtosis at 1 or 10 trades above 3.5; kurtosis at 100 and at 1,000 trades below that; and
    kurtosis at 100 or 1,000 trades between 2.5 and 4.
  - (b) H at about 1,000 trades between 0.4 and 0.6, and higher than H at 10 trades. To be revisited
    once the trial results are in: the providers' memory W is 50–200 steps, roughly 600–2,500 trades
    at N_A = 500, so their effect on H may only show at lags longer than 1,000 trades (e.g. a test over
    1,000–10,000 trades). The check is redone from the saved statistics, so this needs no new runs.
    **Revisited after the trial (D39, trial results):** on the mid-price, H at 1,000 trades is
    0.27–0.55 (median 0.37; 0.37 for the fixed-depth control, 0.47 for Fig. 4), and all but one
    combination reach 0.5 somewhere between about 950 and 3,400 trades. A test over 1,000–10,000
    trades would therefore let nearly everything pass, controls included, and would not separate one
    setup from another. Whether to change (b): **[Open]**.
  - (c) the lag-1 autocorrelation of trade-to-trade changes below 0, and the autocorrelation of
    100-trade changes within ±0.1 at lags 1–5.

**D39. The volatility provider: the first agent to trial. [Assumed]**
- **Idea:** a provider that places its limit orders further from the best price when recent price
  moves have been large. It keeps the idea of Eq. 4 (entry depth widens in turbulent times), but
  reacts to something it can see, the recent volatility, instead of the hidden q(t). Volatility then
  feeds back on itself: providers back away, the book thins near the mid-price, orders move the price
  more, and volatility rises further. Whether this gives bursts or runs away is the first thing to test.
- **Support in the literature** (to be read and checked): optimal market making, where the best spread
  grows with volatility (Avellaneda & Stoikov 2008); the observed link between spread and volatility in
  order-driven markets (Wyart, Bouchaud, Kockelkoren, Potters & Vettorazzo 2008); liquidity providers
  withdrawing from the E-mini as volatility rose during the flash crash (Kirilenko, Kyle, Samadi &
  Tuzun 2017).
- **Decided:** a separate class, `VolatilityProvider`, next to the existing `LiquidityProvider`, which
  stays unchanged so that every earlier experiment still runs exactly as before.
- **Decided: the takers keep the mean-reverting walk of Fig. 4** (their buy probability q(t), D19).
  Only what the providers' entry depth reacts to changes: recent volatility instead of q(t) (Eq. 4).
  Without the walk the takers' chance of buying would stay fixed at 1/2, with no stretches of mostly
  buying or mostly selling. The walk stands in for the persistent order flow of real markets (large
  orders split into many small ones over hours; Lillo & Farmer 2004), and keeping it means the trial
  changes one thing only.
- **Decided: two ways of measuring recent volatility, both available as a setting,** to be compared in
  small runs before one is chosen. Both use changes of the mid-price:
  - **standard deviation of the changes** (as Leal et al. 2016): subtract the average change over the
    window, square, average, take the square root. A large move counts heavily. A steady one-way move
    counts as zero, since every change is the same and none differs from the average.
  - **mean absolute change** (as Kärvik et al. 2018): drop the sign of each change and average the
    sizes. Nothing is subtracted, so a steady one-way move does count, and one large move counts less
    than with squaring.

  Log returns (Veryzhenko & Oriol 2016) are not used separately: price moves are tens of ticks on a
  price of about 10^6 ticks, so a log return is the price change divided by an almost constant number,
  which cancels once recent volatility is compared with typical volatility.
- **Decided: the time horizon is two settings, tried over a small grid.**
  - **k, the length of one change:** the mid-price now minus the mid-price k steps ago. Changes over
    1 step are mostly the price bouncing between bid and ask (in trade time, consecutive trade-to-trade
    changes are correlated at −0.49), and a 10-step window was mostly noise for the momentum traders
    (`../validation/momentum_traders.md`, section 15).
  - **W, the providers' memory:** at each step the volatility is worked out from all the k-step changes
    in the last W steps (overlapping, so about W − k of them). A short memory reacts fast but is noisy:
    the relative error of a standard deviation from n independent changes is about 1/√(2n). A long
    memory smooths over the swings to be followed: the takers' buy probability q(t) changes by its
    typical amount over roughly 250 steps, and Fig. 4's volatility clustering lasts of order 100 steps.
  - **Grid:** k = 5, 10, 20 steps and W = 50, 100, 200 steps, for both measures, in small runs.
- **Decided: two shapes of memory, both tried; the fading one preferred.**
  - **Fixed window:** each change counts equally until it is W steps old, then drops out at once.
  - **Fading:** every past change counts, with a weight that falls by the same factor each step
    (an exponentially weighted average). So that the two shapes compare like for like, the fading
    memory is set to give its changes the same average age as the fixed window (W/2 steps), i.e. a
    weight falling by a factor e every W/2 steps. No sudden drop when a large change leaves the
    window. The momentum traders already use this kind of average for their typical signal size (D31).
- **Decided: recent volatility is compared with a long-run average of itself.** Each provider reacts
  to how unusual the recent volatility is (recent ÷ long-run), not to its raw size in ticks, as Eq. 4
  reacts to |q − 1/2| ÷ √⟨(q − 1/2)²⟩. The long-run average uses a much slower memory than W. Unlike a
  fixed reference measured before the run (as in Eq. 4), it adapts: in a lasting turbulent spell it
  catches up, the ratio drifts back to 1 and the providers stop widening, which damps the feedback
  loop. That suits the first aim, a stable model. Turbulence that lasts is in effect treated as
  normal.
- **Decided: the long-run memory is 5,000 steps,** faded in the same way as the recent memory (average
  age 2,500 steps); 1,000 and 20,000 are also tried. It must be much longer than the recent memory W
  (50–200 steps), or recent ÷ long-run would hardly move from 1; and short enough to adapt, so that it
  averages over the normal swings (Fig. 4's bursts last of order 100 steps, q(t) swings over about 250)
  but drifts during spells much longer than usual. 5,000 steps is 0.5% of a 10^6-step run.
- **Decided: the start of a run.** Until W − k changes (a full window) have been seen, R = 1 and
  λ = λ₀, so the providers behave as in the Fig. 3c model (fixed depth), as the momentum traders follow
  no trend before their window fills (D31). The long-run average then starts from the first recent value
  and is a plain average of all values so far until 1/count falls to its fading weight (count = half its
  memory, 2,500 for 5,000 steps), after which it fades, as the momentum traders' typical size does
  (D31). Its first few thousand steps are therefore rough; in a 10^6-step run that is under 1%, but
  short trial runs leave them out of the statistics (below).
- **Decided: two shapes of reaction, both tried, with coupling C = 1.** With R = recent volatility ÷
  long-run average (about 1 in normal times), the providers' mean entry depth is:
  - **widen only:** λ = λ₀ · (1 + C · max(R − 1, 0)). As in Eq. 4, λ₀ is a floor: providers back away
    when volatility is above normal and never come closer than λ₀.
  - **linear both ways:** λ = λ₀ · (1 + C · (R − 1)). Providers also come closer when it is quieter
    than normal, so the average depth stays near λ₀. With C = 1 this is λ = λ₀ · R, depth in
    proportion to volatility, roughly the relation between spread and volatility seen in real markets
    (Wyart et al. 2008). It cannot go below zero for C ≤ 1; a larger C would need a floor.

  A straight copy of Eq. 4, λ₀ · (1 + C · R), is not used: Eq. 4's |q − 1/2| is zero when the order flow
  is balanced, but normal volatility is not zero (R ≈ 1), so providers would sit at (1 + C) λ₀ even in
  normal times. Eq. 4's C = 10 does not carry over either: R is noisy (with k = 10 and W = 100 an
  estimate rests on about 10 independent changes, so R wobbles by roughly ±20–30% from noise alone),
  and C = 10 would make providers react mostly to that noise. Eq. 4's form also explains Fig. 4's wide
  spread: |q − 1/2| ÷ √⟨(q − 1/2)²⟩ averages about 0.8, so the mean depth there is about 9 λ₀.
- **Decided: no cap on λ.** However large R gets, nothing limits how far out the providers place
  their orders. The only damping is the long-run reference, which catches up during a lasting
  turbulent spell. A short, sharp burst is therefore not limited: if the trial runs show the loop
  running away, a cap is the first thing to reconsider.
- **Decided: every volatility provider has the same settings** (measure, k, W, long-run memory, form,
  C), so they all see the same recent volatility and react to it in the same way, as all providers
  react to the same q(t) in Eq. 4. This is a basic first model. The volatility is then worked out
  once per step instead of once per provider, which keeps runs fast. It also stands for a shared
  reaction across the market: when volatility rises, all of them back away together. Different
  settings per provider (different thresholds or memories) are a later step.
- **Decided: every provider is a volatility provider.** The Fig. 4 providers (Eq. 4) are replaced
  completely; there are no ordinary fixed-depth providers alongside them.
- **Not addressed:** the size of the spread. It is set mainly by the mean entry depth λ₀ = 100 ticks;
  volatility providers would make the spread change with volatility but not make it small.
- **Implementation** (`abm/volatility_provider.py`, moved to `abm/agents/volatility_provider.py` on
  8 December 2026; `run_simulation(volatility=...)`):
  - `VolatilityGauge` works out the depth once per step from the mid-prices up to the end of the step
    before, and every provider receives it, as Eq. 4's λ(t) is passed in. It uses no random numbers:
    with C = 0 a run is identical, step for step, to the fixed-depth run (tested).
  - `VolatilityProvider` is the paper's `LiquidityProvider` with this depth: same chance to act, same
    side choice, same exponential draw of the distance from the price.
  - A step with one side of the book empty (no mid-price) is skipped by the gauge.
  - Fading averages give each new value the weight 1/(average age): 2/W for the recent volatility and
    2/L for the long-run average.
  - R uses the long-run average from before the current value is added.
  - The depth never goes below 1 tick, so the exponential draw stays defined. With C = 1 and the
    "linear" form this is reached only if the mid-price has not moved at all over the whole window.
- **Trial runs** (`experiments/volatility_sweep.py`, `cluster/volatility_sweep.slurm`): all 216
  combinations, plus two controls: Fig. 4 itself and the same takers with a fixed depth (Fig. 3c), 218
  jobs. Each is N_A = 500, 4 runs of 120,000 steps; the first 20,000 steps of each run are left out of
  the statistics while the long-run averages settle. Each combination is checked against D38
  automatically.
- **Trial results (19 November 2026; redone on the mid-price on 20 November, D37).** All 218 jobs
  finished (`results/volatility_sweep/summary.csv` and `summary.png`). There are about 12.5 trades per
  step in every run, so 1,000 trades is about 80 steps. No mid-price gaps occurred. The first
  write-up used the trade price by mistake; the numbers below are all for the mid-price, apart from
  the bid-ask bounce.
  - **No combination passes all three tests.** 136 of 216 pass (a), 1 passes (b) and 4 pass (c).
  - **(b) and (c) do not depend on the providers.** The values are almost the same in every stable
    combination and in both controls:

    | | Model | E-mini |
    |---|---|---|
    | H at 1,000 trades | 0.27–0.55 (median 0.37; fixed depth 0.37, Fig. 4 0.47) | 0.51 |
    | H first reaches 0.5 at | about 950–3,400 trades (fixed depth about 2,000) | about 125 trades |
    | autocorrelation of trade-to-trade changes, lag 1 | 0.00 | −0.06 |
    | autocorrelation of 100-trade changes, lag 1 | −0.37 to −0.06 (stable setups −0.35 to −0.25; controls −0.32, −0.31) | −0.01 |
    | bid-ask bounce (trade price, lag 1; not tested) | −0.49 | −0.32 |

    The only combinations that pass (b) or (c) are four linear ones with W = 50 and L = 5,000 or
    20,000, where the spread has collapsed to 1–3 ticks (see the linear form below). The one that
    passes (b) has a kurtosis of about 500 even at 1,000 trades.

    In both controls the mid-price H falls to about 0.24 at 75–270 trades and only reaches 0.5 at
    about 1,200–2,000 trades. The model's prices therefore move back towards earlier levels over
    roughly 10–200 steps, with or without volatility providers. This matches the Preis model's own H
    below 0.5 at short times, and the strong negative autocorrelation of prices that Farmer, Patelli
    and Zovko (2005) and Smith et al. (2003) report for order books with random order flow.

    The volatility provider changes only the mean distance λ at which providers place their orders,
    and how it varies over time. Everything else is the same in every run of the trial:
    - the takers: market orders, with the buy probability q(t) following the mean-reverting walk;
    - the providers' chance to act, their side choice and the exponential draw of the distance;
    - cancellation: each order in the book removed with probability δ = 0.025 per step;
    - α, μ, N_A and λ₀ = 100.

    Since (b) and (c) come out the same whatever λ does, including in the fixed-depth control, they
    are set by these fixed parts. Which parts is not yet tested. Likely explanations:
    - **The spread comes from λ₀.** Orders are placed about 100 ticks from the price on average, which
      leaves a gap of about 24 ticks between the best bid and the best ask.
    - **The mid-price reverting comes from cancellation (untested).** Orders left in the book hold a
      memory of where the price has been. With δ = 0.025 an order lasts about 1/δ = 40 steps on
      average, about 500 trades. The reversion is strongest at about 6–22 steps (75–270 trades) and has
      faded by about 80–160 steps (1,000–2,000 trades), a few order lifetimes.
    - **H above 0.5 at about 10,000 trades comes from the takers (untested).** q(t) stays away from 1/2
      for about 250 steps at a time, so the order flow leans one way and the price drifts over that
      time. That gives a mid-price H of 0.64–0.68 at about 12,000 trades.

    Varying δ or λ₀ with fixed-depth providers would test the first two.
  - **(a) passes for every widen combination, but it says little.** All 108 widen combinations pass,
    with median kurtosis 53, 5.7, 3.1 and 2.7 at 1, 10, 100 and 1,000 trades, against the E-mini's
    60.9, 8.6, 3.5 and 2.9. The fixed-depth control passes too (50.9, 5.4, 2.9, 2.6), so the pass does
    not come from the volatility provider. At 1–10 trades the values mostly reflect how rarely the
    mid-price moves (unchanged over 93% of trades in the model, 98% in the E-mini; see D38 (a)). At
    100 and 1,000 trades the model is slightly below 3, so its tails there are thinner than a normal
    distribution's; the E-mini is at or slightly above 3.
  - **Widen form: a small effect at C = 1.** Mean depth is 104–112 ticks and the largest depth 207
    ticks (median; 350 at most). The statistics stay close to the fixed-depth control.
  - **Linear form: tails that do not fade, and unstable with long memory.** With L = 1,000 the
    kurtosis comes down more slowly than the E-mini's (median 68, 7.3, 3.9, 3.6), and 12 of the 36
    combinations fail (a). With L = 5,000 or 20,000 the kurtosis stays high at every lag (median 7.4
    and 6.8 at 100 and 1,000 trades for L = 5,000; 20 and 22 for L = 20,000). In 35 of these 72
    combinations the depth reaches the 1-tick floor. With W = 50 the median spread falls to about 7
    ticks and the median kurtosis is 870, 92, 48 and 48. At worst the spread is 1.2 ticks and the
    kurtosis 13,858, 1,414, 683 and 504 (`abs_k20_W50_fixed_L20000_linear`). A likely cause is a
    narrowing loop: in a quiet spell the depth drops below λ₀, so orders sit closer to the price and
    price changes get smaller, so recent volatility falls further below the slowly moving long-run
    average, and the depth drops again. With W = 200 the spread stays at about 24 ticks. The linear
    form with L = 1,000 stays stable (spread 23.5–24.4 ticks).
  - **Settings that hardly matter:** the measure (std or abs), k (5, 10, 20) and fixed against fading
    memory change the results very little. Only W and L matter: a shorter W and a longer L give
    larger and more variable depths and higher kurtosis.
  - **Conclusion from the trial:** most of the gap to the E-mini in trade time comes from the parts
    the trial held fixed (the takers, λ₀ and cancellation), which give the wide spread and the
    reverting price. It does not come from how the providers react to volatility. Whether
    to keep the volatility provider, change it or throw it out (D38): **[Open]**.

**D40. Narrower books: the four strongest setups at λ₀ = 30, 10, 8, 7, 6 and 5. [Assumed]**
- **Why.** In the first trial (D39) tests (b) and (c) fail in every stable setup and in both
  controls, all at λ₀ = 100. Prices in order books with random order flow are known to be
  anti-correlated at short times (Farmer, Patelli and Zovko 2005; Smith et al. 2003), and Smith et
  al. find the effect weaker when ticks are coarse compared with the typical price scale. The model's
  book is also in a different regime from the E-mini. Wyart et al. (2008) separate large-tick
  markets, where the spread is nearly always one tick and the queue at the best price is far larger
  than a trade (trade ÷ queue about 0.01), from small-tick ones (about 0.2–0.3). The E-mini is
  large-tick (spread 1.02 ticks, 99% of the time at one tick, trade ÷ queue 0.012); the model at
  λ₀ = 100 is not even small-tick (spread 24 ticks, never one tick, trade ÷ queue 0.5). The first
  trial varied the depth over time around λ₀ = 100 but never changed λ₀ itself.
- **Values.** At λ₀ = 100 the spread is about λ₀ ÷ 4, which puts the E-mini's one tick at λ₀ ≈ 4.
  A second estimate from the queue: the book holds about 1,200 orders per side at N_A = 500 whatever
  λ₀ is (Eq. 3); spread over about λ₀ ticks, the queue at the best price is roughly 1,200 ÷ λ₀, and
  the E-mini's queue is about 80 trades, which puts λ₀ near 15. This is rough, since market orders
  eat the orders nearest the mid-price.

  A check before the trial (fixed-depth providers, one run of 15,000 steps, the first 3,000 left
  out) found a lower limit:

  | λ₀ | spread (ticks) | median queue at the best price | trades that move the mid-price |
  |---|---|---|---|
  | 10 | 2.4 | 14 | 3.7% |
  | 5 | – | – | 0.54% |
  | 3 | 1.00 | 164 | 0% |
  | 2 | 1.00 | 325 | 0% |
  | E-mini | 1.02 | 173 | 2.4% |

  At λ₀ = 3 and below the queues are so long that the takers never empty one, and the price does not
  move at all; none of the D38 statistics can be computed. The E-mini's mid-price moves on 2.4% of
  trades, between λ₀ = 5 and 10. **Decided:** λ₀ = 30, 10, 8, 7, 6 and 5. Not chosen: 3, 2 and 1
  (a frozen price).
- **Setups.** The first trial's top ten (stable, passing (a) on the mid-price, closest to the
  E-mini) were mostly copies of one setup, since the measure, k and fixed against fading memory
  hardly matter (D39). **Decided:** one setup from each group of form, W and L that behaves
  differently, the closest to the E-mini in its group:

  | Setup | Reaction | W | L | κ₁₀₀ / κ₁₀₀₀ at λ₀ = 100 |
  |---|---|---|---|---|
  | 105 (`std_k20_W200_fading_L1000_linear`) | both ways | 200 | 1,000 | 3.29 / 2.93 |
  | 21 (`std_k5_W100_fading_L1000_linear`) | both ways | 100 | 1,000 | 3.59 / 3.30 |
  | 35 (`std_k5_W200_fading_L5000_linear`) | both ways | 200 | 5,000 | 4.19 / 3.71 |
  | 84 (`std_k20_W50_fading_L20000_widen`) | outward only | 50 | 20,000 | 3.17 / 2.82 |

  "Closest" uses |H₁₀₀₀ − 0.51| ÷ 0.1 + |ρ₁₀₀ + 0.01| ÷ 0.1 + |κ₁₀₀ − 3.5| + |κ₁₀₀₀ − 2.9|. The
  weighting is a choice for ranking only, not a test. The outward-only groups all behave alike and
  close to the fixed-depth control, so one stands for them.
- **Controls.** Fixed-depth providers at every λ₀, to tell the effect of a narrower book from the
  effect of the volatility providers in it.
- **Judging.** As in the first trial: D38 on the mid-price. A setup that loses its fat tails (fails
  (a)) at a smaller λ₀ is dropped. Also reported, though not pass/fail: the share of trades that
  move the mid-price, the spread and its share at one tick, and the median queue at the best price.
- **What changes at small λ₀.**
  - The providers' mean depth cannot go below 1 tick (D39). At λ₀ = 5 the linear form reaches this
    floor when R falls below 0.2, so it rarely matters.
  - The depth draws are coarse: at λ₀ = 5 most orders land 0–10 ticks from the mid-price.
  - Orders are placed on their own side of the mid-price, so they never cross the spread (D6).
  - Trades per step (about 12.5) do not depend on λ₀, so the trade-time scale is unchanged.
- **Runs** (`experiments/lambda_sweep.py`, `cluster/lambda_sweep.slurm`): 5 setups (the control and
  the four) × 6 values of λ₀ = 30 jobs. Each is the same as in the first trial: mean-reverting
  takers, N_A = 500, 4 runs of 120,000 steps, the first 20,000 left out. `collect` sets the first
  trial's λ₀ = 100 results beside them.
- **Trial results (23 November 2026).** All 30 jobs finished (`results/lambda_sweep/summary.csv` and
  `summary.png`; the first trial's λ₀ = 100 results alongside). All on the mid-price, in trade time.
  - **No setup passes all three tests at any λ₀.**
  - **Fixed-depth control:**

    | λ₀ | κ₁₀₀ / κ₁₀₀₀ | H₁₀₀₀ | ρ₁₀₀ | mid moves | spread | spread at 1 tick | queue | (a) |
    |---|---|---|---|---|---|---|---|---|
    | 100 | 2.94 / 2.60 | 0.37 | −0.32 | 7.08% | 24.36 | 0% | 2 | pass |
    | 30 | 2.95 / 2.60 | 0.37 | −0.32 | 5.83% | 7.29 | 0% | 4 | pass |
    | 10 | 3.03 / 2.65 | 0.35 | −0.33 | 3.63% | 2.36 | 11% | 15 | pass |
    | 8 | 3.14 / 2.65 | 0.33 | −0.34 | 3.05% | 1.85 | 28% | 20 | pass |
    | 7 | 3.06 / 2.70 | 0.32 | −0.36 | 2.68% | 1.59 | 44% | 26 | pass |
    | 6 | 3.01 / 2.80 | 0.27 | −0.34 | 1.99% | 1.34 | 67% | 33 | pass |
    | 5 | 8.61 / 2.48 | 0.32 | −0.19 | 0.54% | 1.07 | 93% | 29 | fail |
    | E-mini | 3.5 / 2.9 | 0.51 | −0.01 | 2.35% | 1.02 | 99% | 173 | |

    ρ₁₀₀ is the autocorrelation of consecutive 100-trade changes; "mid moves" is the share of trades
    that change the mid-price; "queue" is the median number of units at the best price.
  - **Setup 84 (outward only, W = 50, L = 20,000):**

    | λ₀ | κ₁₀₀ / κ₁₀₀₀ | H₁₀₀₀ | ρ₁₀₀ | mid moves | spread | spread at 1 tick | queue | (a) |
    |---|---|---|---|---|---|---|---|---|
    | 100 | 3.17 / 2.82 | 0.39 | −0.32 | 7.13% | 26.46 | 0% | 2 | pass |
    | 30 | 3.14 / 2.82 | 0.39 | −0.33 | 5.94% | 7.91 | 0% | 4 | pass |
    | 10 | 3.11 / 2.82 | 0.37 | −0.34 | 3.81% | 2.57 | 9% | 13 | pass |
    | 8 | 3.13 / 2.81 | 0.35 | −0.35 | 3.23% | 2.01 | 22% | 18 | pass |
    | 7 | 3.17 / 2.84 | 0.34 | −0.35 | 2.88% | 1.74 | 36% | 23 | pass |
    | 6 | 2.97 / 2.93 | 0.29 | −0.37 | 2.30% | 1.44 | 57% | 30 | pass |
    | 5 | 4.36 / 3.10 | 0.32 | −0.34 | 1.53% | 1.30 | 72% | 28 | pass |

    It is the only volatility provider setup that works at every λ₀. At λ₀ = 6–10 it is close to the
    control at the same λ₀. At λ₀ = 5 it keeps (a) where the control loses it (κ₁₀ 8.3, E-mini 8.6),
    and its price moves on 1.53% of trades against the control's 0.54%; part of this is that its mean
    depth is 5.9, not 5.
  - **The "both ways" setups freeze in narrow books.** Setup 105 at λ₀ ≤ 8, setup 21 at λ₀ ≤ 10 and
    setup 35 at λ₀ ≤ 8: the mean depth falls to the 1-tick floor and stays there, every order sits at
    the best price (queue 674), and the price stops moving (0% of trades from λ₀ = 7 down for all
    three). Once the price has stopped, recent volatility is zero, so the depth stays at the floor:
    the narrowing loop of D39 becomes permanent. The "both ways" form is therefore not usable in a
    narrow book.
  - **A narrower spread does not fix (b) or (c).** From λ₀ = 100 to 6 the spread falls from about 25
    ticks to about 1.4, but ρ₁₀₀ stays at −0.32 to −0.37 in every stable run, and H₁₀₀₀ falls from
    0.37–0.39 to 0.27–0.35, further from the E-mini's 0.51. The width of the spread is therefore not
    the main reason for failing (b) and (c) (D39 had left this open).
  - **The E-mini's regime is not reached.** At λ₀ = 5–8 the price moves on 1.5–3.2% of trades
    (E-mini 2.35%) and the spread is 1.1–2.0 ticks, but the queue at the best price is 18–33 units
    against 173, and the spread is at one tick only 22–93% of the time. The values of λ₀ that give
    E-mini-sized queues (3 and below) freeze the price (see the check above).
- **Check: more agents (23 November 2026).** Fixed-depth providers, one run of 15,000 steps each, the
  first 3,000 left out:

  | λ₀ | N_A | queue | trade ÷ queue | mid moves | spread at 1 tick |
  |---|---|---|---|---|---|
  | 7 | 500 | 27 | 0.037 | 2.70% | 43% |
  | 7 | 1,000 | 55 | 0.018 | 1.32% | 34% |
  | 7 | 2,000 | 117 | 0.009 | 0.56% | 25% |
  | 10 | 500 | 14 | 0.071 | 3.67% | 10% |
  | 10 | 1,000 | 31 | 0.032 | 1.70% | 5% |
  | 10 | 2,000 | 62 | 0.016 | 0.81% | 2% |

  The queue grows in proportion to N_A, and at N_A = 2,000, λ₀ = 7 trade ÷ queue matches the
  E-mini's 0.012 while the price still moves. But the takers' orders, and the imbalance from q(t)
  that pushes the price through a queue, grow in proportion to N_A as well, so the number of price
  moves per step stays about the same (about 3,300–4,100 per run at λ₀ = 7) and the share per trade
  falls as 1/N_A. The spread does not narrow towards one tick. Phase 1 also found the short-lag
  anti-correlation slightly stronger with more agents (H at Δτ = 100 of 0.23, 0.21 and 0.19 for
  N_A = 125, 250 and 500; D11). Larger orders would not help either: scaling limit and market orders
  together only changes the units; larger limit orders alone act like more providers; larger market
  orders alone empty queues faster but raise trade ÷ queue, away from 0.012.
- **What the E-mini implies.** Its queue at the best price is about 80 median trades, yet the price
  moves about every 40 trades. Trades of median size cannot empty a queue that fast even if all of
  them hit the same side, so real queues must mostly shrink in another way: cancellations, or
  occasional trades far larger than the median. In the model every order is cancelled at the same
  rate (δ = 0.025 per step) wherever it sits. How queues at the best price empty: **[Open]**.
- **Open after the trial:** whether to keep setup 84, and at which λ₀. Settled in D46: dropped.

---

**D46. Volatility providers with the splitting takers. [Assumed]**
- **Why.** The volatility providers (D39, D40) have only been run with the paper's random takers
  (q(t) on), and the splitting takers (D42) only with fixed-depth providers. Splitting gave the
  E-mini's trade-sign autocorrelation, and in D40 setup 84 kept (a) at λ₀ = 5 where the fixed-depth
  control lost it. The two were never run together. The result may be close to fixed depth, but it
  could still be better. The volatility providers also react to the recent volatility of the
  mid-price, which the splitters' persistent order flow changes, so their depth may behave
  differently. In D40 the "both ways" setups froze in narrow books: once the price stopped moving,
  their depth fell to the 1-tick floor and stayed there. Persistent order flow might keep the price
  moving and stop this.
- **Decided: the takers are the best splitting setup of D42:** α = 1.6, N = 1, f = 0.85, with q(t)
  off for the other 15% of takers (also the splitting takers of D45).
- **Decided: the providers of D40:** the fixed-depth control and volatility provider setups 105, 21,
  35 (both ways) and 84 (outward only); their settings are in the D40 table.
- **Decided: λ₀ = 100, 10, 7 and 5.** 100 links to the first trial (D39) and to D42's λ₀ = 100 runs;
  7 is where the splitting results came closest to the E-mini; 10 and 5 bracket it, and λ₀ = 5 is
  where setup 84 kept (a) in D40 while the control lost it.
- **Everything else as before:** N_A = 500, 4 runs of 120,000 steps, the first 20,000 left out, on
  the per-trade mid-price (D43). The control overlaps D42 at λ₀ = 100 and 7; it is run again so that
  every result comes from the same code.
- **Judging.** The D38 tests on the mid-price, set beside the E-mini on the sign autocorrelation
  (D41), the response function and the mid-price moves (D44), the spread and its share at one tick,
  and the queue at the best price. Also reported: the providers' mean depth and the share of steps it
  spends at the 1-tick floor, to show a frozen book.
- **Implementation** (`experiments/volatility_splitting_sweep.py`; `cluster/volatility_splitting_sweep.slurm`,
  jobs 0–19; `tests/test_volatility_splitting.py`):
  - `simulate` in `experiments/volatility_sweep.py` takes an optional `splitting`. With it, the
    share f of the takers are splitters and the other takers have q(t) off; without it a run is
    exactly as before (checked in a test).
  - The Fig. 4 control cannot be combined with splitting, since it needs q(t).
- **Preview before the trial** (one run of 15,000 steps each, the first 3,000 left out):

  | providers | λ₀ | mean depth | steps at the floor | mid moves | spread | at one tick | queue |
  |---|---|---|---|---|---|---|---|
  | fixed depth | 7 | 7.0 | 0% | 5.9% | 1.41 | 60% | 26 |
  | setup 105 | 7 | 1.0 | 100% | 0% | 1.00 | 100% | 677 |
  | setup 21 | 7 | 1.0 | 100% | 0% | 1.00 | 100% | 677 |
  | setup 35 | 7 | 1.0 | 100% | 0% | 1.00 | 100% | 676 |
  | setup 84 | 7 | 7.6 | 0% | 7.1% | 1.51 | 53% | 23 |
  | fixed depth | 5 | 5.0 | 0% | 1.2% | 1.09 | 91% | 39 |
  | setup 84 | 5 | 5.8 | 0% | 2.9% | 1.20 | 81% | 34 |
  | E-mini | | | | 2.35% | 1.02 | 99% | 173 |

  The splitters do not stop the "both ways" setups freezing at λ₀ = 7: the depth falls to the floor,
  every order sits at the best price, and unit market orders cannot empty a queue of about 680. Setup
  84 at λ₀ = 5 moves the mid-price on 2.9% of trades with the spread at one tick 81% of the time.
- **Trial results** (30 November 2026; all 20 jobs; `results/volatility_splitting_sweep/`:
  `summary.csv`, `hurst.png`, `response.png`). All with the splitting takers, on the mid-price, in
  trade time:

  | providers | λ₀ | κ₁₀₀ / κ₁₀₀₀ | H(10) / H(1,000) | ρ₁₀₀ | mid moves | spread | at one tick | queue | depth at the floor | tests passed |
  |---|---|---|---|---|---|---|---|---|---|---|
  | fixed depth | 100 | 2.8 / 4.6 | 0.36 / 0.51 | −0.24 | 56% | 19.7 | 0% | 2 | | (a), (b) |
  | fixed depth | 10 | 2.8 / 4.2 | 0.33 / 0.49 | −0.27 | 12% | 1.98 | 27% | 15 | | (a), (b) |
  | fixed depth | 7 | 2.8 / 4.0 | 0.34 / 0.48 | −0.30 | 6.1% | 1.42 | 59% | 26 | | (a), (b) |
  | fixed depth | 5 | 5.9 / 3.8 | 0.40 / 0.47 | −0.21 | 1.2% | 1.08 | 92% | 39 | | (a), (b) |
  | setup 105 | 100 | 3.6 / 18.7 | 0.37 / 0.53 | −0.24 | 55% | 19.6 | 0% | 2 | 0% | (a), (b) |
  | setup 105 | 10 | 5.2 / 8.4 | 0.33 / 0.50 | −0.26 | 7.3% | 1.62 | 57% | 48 | 36% | (b) |
  | setup 21 | 100 | 4.4 / 5.4 | 0.37 / 0.46 | −0.26 | 54% | 19.8 | 0% | 2 | 0% | (b) |
  | setup 35 | 100 | 5.6 / 8.3 | 0.36 / 0.47 | −0.24 | 54% | 19.8 | 0% | 2 | 0% | (b) |
  | setup 35 | 10 | 642 / 966 | 0.35 / 0.35 | −0.05 | 0.09% | 1.01 | 100% | 674 | 99% | (c) |
  | setup 84 | 100 | 3.4 / 4.8 | 0.37 / 0.51 | −0.24 | 57% | 21.8 | 0% | 2 | 0% | (a), (b) |
  | setup 84 | 10 | 3.1 / 4.4 | 0.33 / 0.50 | −0.27 | 13% | 2.17 | 23% | 13 | 0% | (a), (b) |
  | setup 84 | 7 | 3.1 / 4.1 | 0.33 / 0.48 | −0.29 | 7.5% | 1.55 | 51% | 23 | 0% | (a), (b) |
  | setup 84 | 5 | 5.2 / 5.0 | 0.36 / 0.46 | −0.27 | 3.0% | 1.22 | 80% | 34 | 0% | (b) |
  | E-mini | | 3.5 / 2.9 | 0.41 / 0.51 | −0.01 | 2.35% | 1.02 | 99% | 173 | | |

  Setups 105, 21 and 35 at λ₀ = 7 and 5, and setup 21 at λ₀ = 10, froze completely: the depth sat at
  the 1-tick floor in every step, the queue at the best price was 674 and the mid-price never moved,
  so no price statistic can be computed. The sign autocorrelation at lag 1 is 0.41 in every run (the
  E-mini: 0.45), as it depends only on the takers.
- **Reading:**
  - **No setup passes all three tests.** Every setup whose price moves passes (b) and fails (c), with
    ρ₁₀₀ between −0.21 and −0.30.
  - **Setup 84 behaves like fixed depth.** At every λ₀ its H(1,000), ρ₁₀₀ and H curve are within
    about 0.03 of the control's at the same λ₀. At λ₀ = 5 the result of D40 is reversed: setup 84
    fails (a) (κ₁₀₀ 5.2, κ₁₀₀₀ 5.0) and the control passes. Setup 84 at λ₀ = 5 is still the closest to
    the E-mini on the mid-price moves (3.0%), the share at one tick (80%) and the queue (34).
  - **The "both ways" setups freeze in narrow books, splitters or not.** Once the depth is at the
    floor, unit market orders cannot empty a queue of 674, so the price stops and the measured
    volatility stays at zero. Setup 105 at λ₀ = 10 spends 36% of steps at the floor and fails (a); setup
    35 at λ₀ = 10 is almost frozen (99% of steps), and its pass of (c) comes from a price that hardly
    moves.
  - **At λ₀ = 100 the "both ways" setups slow the long-lag growth of the impact.** R(10,000) ÷ R(100)
    is about 10 for the control, 9 for setup 105, 7 for setup 21 and 4 for setup 35 (the E-mini about
    1.7), and setup 35's H levels off near 0.53–0.55 instead of overshooting to about 0.63. Depth that
    narrows when the market is quiet and widens when it is volatile therefore works against the trend
    of D44's problem 1, but only in wide books (spread about 20 ticks), and it fails (a) there.
  - **The better H(1,000) comes from the splitters, not the providers:** 0.46–0.51 here against
    0.23–0.31 for the same providers with random takers (D40, rerun in D43).
- **Decided: setup 84 is dropped.** With the splitting takers it adds nothing to fixed-depth
  providers in the books that matter (λ₀ = 5–10). This settles the open question of D40.
