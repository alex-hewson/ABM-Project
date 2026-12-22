# Decisions: queue dynamics

Decisions for the part of the project that measures how the queues at the best prices change, in the
E-mini and in the model, and then gives the agents a response to them (branch `queue-dynamics`).
Earlier decisions are in `docs/decisions.md` (D1–D37), `docs/volatility_provider/decisions.md`
(D38–D40, D46), `docs/takers/decisions.md` (D41–D44), `docs/providers/decisions.md` (D45),
`docs/measurement_agents/decisions.md` (D47, D49) and `docs/simulation/decisions.md` (D48); numbers
carry on from there, so every D number stays unique.

**[Assumed]** = own choice · **[Checked]** = verified against theory or tests · **[Open]** = not yet decided.

---

**D50. Measure the dynamics of the queues at the best prices, in the E-mini and the model. [Assumed]**
- **Why.**
  - The model's price either freezes or flickers. With deep queues at the best price (Bouchaud et al.
    placement, D45; small λ₀, D40) the queues almost never empty and the mid-price moves on 0.14% of
    trades or fewer, against 2.35% in the E-mini. With shallow queues the spread opens and closes by
    half a tick (D44). How real queues at the best price empty is the open question of D40 and D45.
  - In the model every resting order is cancelled with the same chance per step wherever it sits, and
    the takers trade the same way whatever the book looks like: no agent responds to the queues.
  - At the supervisor meeting of December 2026: "there must be an algorithmic response to changing
    conditions, can we figure out the algorithm", and as few assumptions as possible, as closed a
    system as possible. The aim here is to measure that response in the E-mini, so that the agents'
    response (D51) comes from data rather than from a chosen rule.
- **What the literature measures** (D45 has the details):
  - Huang, Lehalle and Rosenbaum (2015), France Telecom: the rates at the best queue of new limit
    orders, cancellations and market orders as functions of the queue's size. Limit orders arrive at
    about the same rate whatever the size; cancellations rise with the size, then level off; market
    orders become more frequent as the queue gets smaller.
  - Garèche, Disdier, Kockelkoren and Bouchaud (2013), NASDAQ, from best quotes alone: the mean and
    the spread of the change in the queue's size per event, as functions of its size. Queues drift
    back towards a typical size, and large queues swing far more than small ones.
  - Cont and de Larrard (2013): with orders arriving at about the rate they leave, the time until a
    queue empties depends on the two queue sizes and the rate of events; after a price move the new
    queues are drawn from a fixed distribution.
  - Eisler, Bouchaud and Kockelkoren (2012), large-tick NASDAQ shares: about 15–20 new limit orders
    and cancellations at the best prices for each market order. In the model the estimate is about
    1.5 (D45).
- **Decided: this decision only measures.** No agent changes. The agents' response comes in D51, so
  that a change in the results can be put down either to the measuring or to the new behaviour.
- **What the E-mini file allows** (`inspect` output, December 2026; whole file unless stated):
  - One contract, timestamps to the nanosecond, no row earlier than the row before; quote rows always
    have all four fields.
  - 9.6 million quote rows and 3.2 million trade rows. 66% of trades share their timestamp with the
    trade before (later fills of one order), which leaves about 1.1 million market orders: about 3
    quote rows per trade and about 9 per market order. Eisler et al. count 15–20 limit orders and
    cancellations per market order, so the quote rows combine several events, or events happen away
    from the best prices. **Only net changes of the queue can be measured,** not the individual
    limit orders and cancellations.
  - 23% of trades have a last quote with their own timestamp, so the file does not show whether that
    quote came before or after the trade. The trade's side is the same by either quote for 97.6% of
    first fills and 95.5% of later fills, so the trade-sign statistics are safe, but a change in the
    queue at that timestamp could be read wrongly if the rows were taken in file order.
  - Of first fills, 3.4% lie outside the last earlier quote; of later fills, 11.7%, as expected when a
    large order eats through the best price into the next.
  - Locked or crossed quote rows: 0.3%; trades without a size: 0.3%.
- **Decided: every timestamp is one batch.** All rows with the same timestamp are taken together, so
  the order of the rows within it does not matter. For each batch and each side (bid and ask):
  - V = the units at the best price on that side in the last quote before the batch, and V′ = the
    units at that side's best price in the last quote of the batch.
  - If the best price on that side is the same before and after the batch:
    - ΔV = V′ − V, the change in the queue;
    - T = the units traded at that price in the batch (market orders hitting that queue);
    - N = ΔV + T, the net new orders: N > 0 is net limit orders, N < 0 net cancellations.
  - If the best price on that side changes in the batch, the batch is a **price move** on that side
    (below), and ΔV, T and N are not defined for it. (Changed while building: see "Two changes" below.)
  - A batch with no quote row and no trade at that side's best price does not touch that side.
- **Decided: the units of V.** V, ΔV, T and N are divided by the median trade size: 2 contracts in
  the E-mini (so its median best queue of 172 contracts is 86 trade sizes), 1 unit in the model. Both
  markets are then compared as how many typical trades the queue can absorb. The E-mini's V runs
  from under 1 to about 4,500 trade sizes, so V is grouped in log-spaced bins (each bin twice the
  size of the one before). Contracts are reported as well.
- **Decided: what is measured, as a function of V** (the queue's own size only; the opposite queue
  only for price moves):
  - **The mix of what happens to the queue** (no clock needed). Of the batches that touch a side with
    queue V: the share with a market order at that price (T > 0), π_M(V); with net limit orders
    (N > 0), π_L(V); with net cancellations (N < 0), π_C(V). A batch can count in two of them (for
    example a market order and net new orders), so they need not add up to 1; the share with both is
    reported.
  - **The drift and the swing of the queue** (Garèche et al.): F(V) = ⟨ΔV | V⟩ and
    D(V) = ½⟨ΔV² | V⟩ per batch, and F split into its parts: ⟨N | V⟩ and −⟨T | V⟩. F > 0 at small V and
    F < 0 at large V means queues drift back towards a typical size; D(V) says how fast a queue of
    size V can reach zero.
  - **How busy the queue is:** batches touching the best queues per trade, and the share of the
    queue V traded and cancelled per trade (⟨T⟩ and ⟨N⟩ per trade). Per trade, since the model has
    steps and the E-mini seconds, as for all the earlier statistics.
- **Decided: what is measured at price moves.** A price move on a side is either the queue there
  emptying (the best bid falls or the best ask rises) or a new better price opening inside the spread
  (the best bid rises or the best ask falls). For each:
  - the queues on both sides just before it (V_bid, V_ask) and the new best queue just after it;
  - the chance that the next move of the mid-price is up, given the imbalance
    I = (V_bid − V_ask)/(V_bid + V_ask) before the batch, in bins of I;
  - when a queue empties, the chance that the next change of that side's best price takes it back to
    the old price (the queue refilled, as Garèche et al.'s π₊; in the E-mini a refill within one
    timestamp is not seen at all).
- **Decided: which data.** The same days and hours as `stats` (5 and 7 May 2010, 13:30–20:15 UTC).
  Batches with a locked or crossed quote, or with a trade without a size, are left out. Only the
  statistics are saved, never rows of the data.
- **Decided: the model goes through the same code.**
  - The model writes out the same two kinds of row as the E-mini file: a trade row for every fill,
    and a quote row (best bid and ask and the units at each) after every event that changes them. Its
    timestamp is a counter of events: every new limit order, every cancellation and every market order
    is one event, and all fills of one market order share its timestamp, as in the E-mini.
  - The model also keeps its true events (each limit order and cancellation at the best price, with
    its size). Read through the batch method, the model's rows must give back exactly its true net
    changes: a check of the method against a known answer, which the E-mini cannot give.
  - The model's events are not combined the way the E-mini's quote rows are. To see what combining
    does to the measures, the model's events are also grouped into batches of several events (about
    3 quote rows per trade, as in the E-mini) and measured again. (Changed while building: see "Two
    changes" below.)
  - This needs the book to report every event, not only trades (D49 leaves this to D50), through the
    event recorder (D47).
- **What it cannot measure:** individual limit orders and cancellations in the E-mini (only net
  changes per timestamp); hidden or implied orders, which can make trades look larger than the queue
  shown; anything away from the best prices.
- **Decided: two model setups,** one with shallow and one with deep queues at the best price, both
  with the splitting takers of D42 (α = 1.6, N = 1, f = 0.85, q(t) off):
  - fixed-depth providers at λ₀ = 7 (median queue about 26 units, mid-price moves on about 6% of
    trades; D45, D46);
  - Bouchaud et al. placement with crossing orders drawn again (D45: the E-mini's spread, a queue of
    about 68 units, mid-price moves on 0.14% of trades).
- **Decided: the grouping check is kept.**
- **Two changes while building (19 December 2026):**
  1. **A queue that empties counts in the shares.** As first written, a batch in which a side's best
     price changes was left out of π_M, π_L and π_C. But a market order that takes the last of a queue
     moves the price, so the shares would have missed exactly the batches in which takers finish off a
     thin queue (in a preview, π_M was 0 for queues of one unit). **Decided:** when a queue empties (the
     best bid falls or the best ask rises), the old queue went from V to 0, so ΔV = −V, T = the units
     traded at the old price, and N = ΔV + T (the part of the queue cancelled rather than traded). It
     counts in π_M, π_L, π_C and in the units per trade, and a new share π_E(V) gives how often a batch
     that touches a queue of size V empties it. F(V) and D(V) keep only the batches at an unchanged best
     price, as Garèche et al., who treat price moves apart. When a better price opens inside the spread
     the old queue is no longer the best, and it is not counted.
  2. **The groups are 3 and 10 events, not "about 3 quote rows per trade".** In a preview (fixed
     depth, λ₀ = 7, the paper's takers, 2,500 steps measured) the model makes about 10 events per
     trade, but only about 2 of them change the best quotes, against about 3 quote rows per trade in
     the E-mini. Grouping only lowers the model's number, so it cannot be matched to the E-mini's.
     **Decided:** groups of 3 and 10 events, to show how much combining events bends each measure.
     (Corrected 22 December: this compared rows with changes. Counted per timestamp the E-mini has 1.01
     best-quote changes per trade, fewer than the model's 2.0 and 2.6 before grouping.)
- **The late-quote check (22 December 2026).**
  - **Why.** In the first E-mini results up to 34% of the timestamps with a trade have no change in the
    best quotes. If a trade's quote update comes at a slightly later timestamp, the trade's batch counts
    as net limit orders equal to the trade, and the quote's batch as net cancellations; a quote slightly
    before its trade does the same the other way round. The shares with net limit orders and with net
    cancellations, and the part of an emptied queue that was cancelled, would then be too large.
  - **Decided:** the `emini` command also counts, for each trade at the best price whose side's quote
    does not change at its timestamp (an unmatched trade), how long until that side next changes and
    whether the queue then falls by exactly the units traded; and, for the first such trade after a
    change, how long since that change and whether the queue then fell by exactly its units.
  - **The control** is the same question about the opposite side, which the trade did not touch: how
    often the units agree by chance.
  - **For the queues that emptied:** the part cancelled, first counting only trades of the same
    timestamp, then also unmatched trades just before and trades at the old price just after, within
    windows of 1 µs to 1 s. A longer window can only lower the part cancelled.
  - **Result: quotes are often late.** Of the trades at the best price (one per timestamp and side), 28%
    are unmatched, with 48% of the units traded. For 96% of these the side next changes within 100 ms, and
    the queue then falls by exactly the units traded in 44% of cases, against 4% by chance. This is
    the same as for trades whose quote changes at their own timestamp (44%), so nearly all unmatched
    trades are ordinary trades with a late quote. Beyond 100 ms the agreement drops to 18% (14% by
    chance). Quotes before their trade are rare (6–8% agree, against 5–7% by chance).
  - Of the units in emptied queues, 83% look cancelled by timestamp alone, 36% with trades within 10 ms
    and 7% within 100 ms. The first E-mini results by timestamp alone are therefore not used.
- **Decided: late quotes are matched to their trades (22 December 2026).**
  - A trade at a side's best price, in a batch where that side does not change, is counted in the batch
    in which that side next changes, if that is at most 100 ms later. Otherwise it stays in its own
    batch: the queue was refilled.
  - The units need not agree. Over any stretch of time the change in a queue is the net new orders less
    the trades, so N = ΔV + T still holds.
  - 100 ms is taken from the check: the agreement holds up to there and drops beyond.
  - The batches, the quotes and the price moves stay the same; only the trades move. The measures by
    timestamp alone are saved and printed next to the matched ones.
  - The model's quotes are never late, so its results stand.
  - Not covered: quotes that come before their trade (rare), and trades away from the best price in the
    last quote (7.3% of trades), some of which follow a quote that is late.
  - [Open] The statistics of D37 and D41–D44 use the last quote before each trade, which can be out of
    date when trades follow each other quickly. The response function at short lags is the most exposed.
    **Check (22 December 2026):** `python -m experiments.emini late-quotes PATH`
    computes every statistic of `stats` with the quote before each trade taken in three ways: the last
    quote row, as in D37 (which must repeat the saved statistics exactly); the last quote with an
    earlier timestamp; and the same with late quotes moved back to just after the trade that caused them
    (up to 100 ms, as above). In the model with 30% of the quotes after market orders made late, moving
    them back cuts the trades with a wrong mid-price from 5.2% to 1.2%
    (`tests/test_emini_late_quotes.py`).

    | | last row (D37) | earlier timestamp | late quotes moved |
    |---|---|---|---|
    | first fills at the best bid or ask | 97.1% | 96.9% | 98.5% |
    | trades with another mid-price than by the last row | | 1.1% | 6.1% |
    | kurtosis at 1, 10, 100, 1,000 trades | 60.9, 8.6, 3.5, 2.9 | 67.5, 8.7, 3.5, 2.9 | 67.1, 8.7, 3.4, 2.9 |
    | H(10), H(950) | 0.41, 0.51 | 0.41, 0.51 | 0.41, 0.52 |
    | autocorrelation of trade-to-trade changes, lag 1 | −0.06 | −0.02 | −0.02 |
    | ρ₁₀₀ | −0.01 | −0.01 | 0.00 |
    | sign autocorrelation per order, lags 1, 10, 100, 1,000 | 0.45, 0.08, 0.032, 0.002 | 0.46, 0.08, 0.034, 0.002 | 0.46, 0.08, 0.033, 0.003 |
    | R per order at 1, 100, 10,000 | 0.059, 0.350, 0.590 | 0.054, 0.349, 0.584 | 0.053, 0.315, 0.549 |
    | mean spread; at one tick | 1.02; 99% | 1.01; 99% | 1.06; 96% |
    | next mid-price change the other way; exactly undone | 71%; 58% | 66%; 54% | 65%; 52% |

    **Result:** the last row repeats the saved statistics exactly, and no conclusion of D37–D46 changes: the
    E-mini passes all three D38 tests in every version. The lag-1 autocorrelation is the only
    statistic that changes by a large factor: it is a third as large without the quotes that share their
    trade's timestamp. The response at 100 to 10,000 trades is 7–10% smaller with late quotes moved, still
    about six times the model's at λ₀ = 7. Some of the wider spread in the last column comes from moving
    one side of the quote before the other.
  - **Decided (22 December 2026): the E-mini statistics use the last quote with an earlier timestamp**
    (`stats`, and so every comparison with the model). It never shows the trade's own effect, all the
    fills of one order get the same quote, as in the model (D49), and it needs no matching rule. The
    E-mini values in D37–D46 were taken with the last quote row; the first two columns of the table give
    the old and new values. Others that change: the mid-price moves on 2.15% of trades (2.35% before),
    the median queue is 174 contracts (173), and the median number of trades between mid-price changes is
    27 (23). The old statistics are kept in `results/emini/emini_stats_last_row.pkl`.
- **Implementation:**
  - The book reports every limit order, market order and cancellation, after it has changed, to an
    `on_event` hook (`BookEvent`, `abm/orderbook.py`), as it reports trades to `on_trade` (D49).
  - `analysis/queue_dynamics.py`: `RowBatcher` turns rows of trades and quotes into one batch per
    timestamp; `QueueMeter` adds up the measures in plain sums, which can be added over runs and days
    (`combine`); `measures` works out the shares, F, D and the rest at the end. Bins with fewer than
    50 batches are left empty.
  - `QuoteTape` (`abm/measurement_agents.py`), a measurement agent: it writes the model's trade and
    quote rows event by event and feeds them straight to one batcher per group of events, so no rows
    are kept. `run_simulation(queue_tape=...)` switches it on; its sums are in
    `result.queue_dynamics`. It uses no random numbers.
  - `experiments/queue_dynamics.py`: `emini PATH` (sums only, in `results/queue_dynamics/emini_queue.pkl`),
    `run` for the two model setups (`cluster/queue_dynamics.slurm`, jobs 0–1), and `collect` (tables,
    and figures `queue_dynamics.png` with the groups and `queue_dynamics_events.png` without).
  - In the E-mini, quote rows earlier on a day set the quote in force when the session starts; each day
    starts afresh.
  - `analysis/late_quotes.py`: `LateQuoteCheck` is fed the same batches as the `QueueMeter`; its sums are
    saved with the others in `emini_queue.pkl`. `LateQuoteMatcher`, in the same file, stands between the
    `RowBatcher` and the `QueueMeter` and moves the trades; it holds the last 100 ms of batches.
- **Checked** (`tests/test_queue_dynamics.py`, 19 December 2026; the late-quote check 22 December):
  - The late-quote check on a made-up stream with known answers, and on the model's own rows with every
    quote, or every trade, moved 500 ns later: emptied queues then look cancelled by timestamp, and the
    1 µs window gives back the true part cancelled.
  - The matching on a made-up stream with known answers (a quote exactly 100 ms late is matched, one
    101 ms late is not; no trade lost or counted twice), and on the model's rows: with every quote 500 ns
    late it gives back every true sum by queue size exactly, and with no late quotes it changes nothing.
  - A made-up stream with known answers: the shares, F and D, the queue before and after emptying,
    the refill, the imbalance before each mid-price move and the units per trade.
  - Shuffling the rows within each timestamp gives exactly the same sums.
  - **The model's rows give back its true events exactly:** for every event that changes a best queue
    without moving its price, (ΔV, T, N) from the rows equals what the event's kind, side, price and
    size say, for both setups (1,946 and 2,837 changes in short runs).
  - A run with the tape is identical to one without it (the D47 fingerprint, which now leaves out the
    new field `queue_dynamics`).
  - The `emini` command on a made-up file: the session hours, the days, a new day starting afresh, a
    trade without a size left out, and sizes in units of 2 contracts.
  - The tests of the book, the measurement agents, the simulation, the step loop, placement, order
    splitting and the E-mini loader still pass.
- **Results (22 December 2026).** Both model jobs finished (4 runs of 120,000 steps each); the E-mini with
  late quotes matched. Figures `results/queue_dynamics/queue_dynamics_events.png` and, with the grouped
  events, `queue_dynamics.png`.

  | | E-mini | fixed depth, λ₀ = 7 | Bouchaud et al. placement |
  |---|---|---|---|
  | units added (net) per unit traded at the best | 1.41 | 0.79 | 1.28 |
  | units cancelled (net) per unit traded at the best | 1.02 | 0.13 | 0.33 |
  | mid-price moves per trade | 0.025 | 0.067 | 0.0016 |
  | units in emptied queues cancelled, not traded | 4% | 0.1% | 0% |
  | emptied queues that held 8 units or more / 32 or more | 51% / 21% | 0% / 0% | 0% / 0% |
  | emptied queues refilled at the old price next | 66% | 91% | 80% |
  | next mid-price move up, at the lowest / highest imbalance | 0.20 / 0.78 | 0.09 / 0.91 | 0.26 / 0.73 |

  | share of batches, by queue size V | V = 1 | 4–7 | 16–31 | 64–127 | 256–511 |
  |---|---|---|---|---|---|
  | π_M, E-mini | 0.53 | 0.46 | 0.29 | 0.17 | 0.16 |
  | π_M, fixed depth | 0.47 | 0.52 | 0.53 | 0.52 | |
  | π_M, Bouchaud et al. | 0.45 | 0.47 | 0.46 | 0.36 | 0.34 |
  | π_C, E-mini | 0.12 | 0.19 | 0.29 | 0.42 | 0.47 |
  | π_C, fixed depth | 0.00 | 0.02 | 0.05 | 0.15 | |
  | π_C, Bouchaud et al. | 0.00 | 0.00 | 0.03 | 0.15 | 0.32 |

  (V = 1 is the bin from 1 to under 2 units.)
- **Reading:**
  - **Queues in the E-mini empty through trades, often large ones.** Hardly any of the units in emptied
    queues are cancelled, and half of these queues held 8 units or more in the last quote before. In the
    model every order is one unit, so a queue can only empty from one unit. This answers the open question
    of D40 and D45: of its two candidates, cancellations or occasional large trades, it is the trades.
  - **Market orders favour thin queues in the E-mini.** Batches with net limit orders are about as common
    as batches with a market order at 1 unit (1.1 to 1) and three times as common from 64 to 255 units. In
    the fixed-depth model the ratio falls instead, from 1.1 to 0.6; with Bouchaud et al. placement it stays
    at 1.0–1.4. The model's takers do not look at the queue.
  - **Trades are larger into larger queues:** on average 6.3 units per batch with a trade at V = 32–63 and
    10.6 at 256–511. At smaller V the queue itself limits the size.
  - **Cancellations rise with the queue and level off,** as Huang et al. found (π_C about 0.46 from 256
    units). The model's rise too, since every order is cancelled with the same chance, but they are
    much rarer, above all at small queues.
  - **The pull back to a typical size:** F changes sign near 50–60 units in the E-mini and with Bouchaud
    et al. placement, and near 3 with fixed depth. F leaves out the batches that empty the queue; with
    them the E-mini's change of sign is lower, near 20–30 units.
  - **Grouping the model's events** by 3 or 10 does not bring about the E-mini's fall in π_M from the
    smallest queues, nor its cancellations at small queues.
- **Limits:**
  - The shares say what happens to a queue of size V, not how often per second. A lower π_M at large V can
    come from fewer market orders or from more of the other events.
  - V is in median trades, which are single fills. A batch with a trade averages 7.5 units in the E-mini
    against 1 in the model, so part of the gap in F and D comes from this choice of unit. A batch can hold
    more than one market order.
  - 1.8% of trades (28,024) are left out by the matching, because their quote change falls in a batch that
    is left out (a locked or crossed quote, or a trade without a size).
  - Two days of data, both next to the flash crash of 6 May 2010.
- **For D51:** the largest differences are the size of the orders, the takers' preference for thin queues,
  and the number of cancellations. What the agents respond to, and how: **[Open]**.
