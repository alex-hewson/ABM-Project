# Decisions: measurement agents

Decisions for the part of the project that turns everything the model measures into agents of their
own (branch `measurement-agents`). Earlier decisions are in `docs/decisions.md` (D1–D37),
`docs/volatility_provider/decisions.md` (D38–D40, D46), `docs/takers/decisions.md` (D41–D44) and
`docs/providers/decisions.md` (D45); numbers carry on from there, so every D number stays unique.

**[Assumed]** = own choice · **[Checked]** = verified against theory or tests · **[Open]** = not yet decided.

---

**D47. Measurement agents: every measure is an agent of its own. [Assumed, Checked]**
- **Why.** At the supervisor meeting of 26 November 2026 it was asked that any measure in the model
  be an agent of its own: for example, one agent that only measures volatility, and a queue agent
  that knows the queue at each price level. The interactions are then easier to see: which agent
  reads which measure, and how often it is updated. A queue agent is also what queue-reactive
  behaviour would need (takers more active when the best queue is small, Huang, Lehalle and Rosenbaum
  2015), the next open question (D40, D45).
- **Where the measuring is now.** In three places:
  - the volatility providers' `VolatilityGauge` (D39), which reads the mid-price at the end of each
    step and works out both the volatility ratio R and the providers' depth;
  - the momentum traders' trend reader and their memory of recent mid-prices;
  - the simulation loop, which records the series for the analysis: the mid-price and number of
    orders each step, the best prices and the units at them, the orders and units on each side, the
    book's shape (Fig. 2b), every trade and the mid-price just before it, and per-step summaries of
    the trade prices.
- **Decided: a reorganisation only.** The measuring moves into measurement agents, and every run
  stays exactly the same, checked by the existing tests that compare whole runs. New behaviour that
  uses the measurement agents (such as takers reacting to the queue) comes in later decisions, so that
  any change in the results can be put down to that behaviour and not to the rewrite.
- **Decided: what a measurement agent is.** An agent that places no orders and uses no random
  numbers, so it cannot change a run. It observes once at the end of every step, after all trading,
  and publishes what it measures, both for other agents to read and as a record for the analysis.
  The measurement agents are in their own file, `abm/measurement_agents.py`, apart from the trading
  agents.
- **Decided: the end of each step.** The state of the book at the end of a step follows from
  everything that happened in it. Results over other blocks of time, or event by event, come from
  the event agents below.
- **Decided: the measurement agents:**

  | agent | publishes, at the end of each step | read by | replaces |
  |---|---|---|---|
  | queue agent | the units at every price level on both sides; the best bid and ask; the units at each best price; the orders and units on each side; snapshots of the book's shape (Fig. 2b) | the analysis; later, queue-reactive agents | the recording of the book in the simulation loop |
  | mid-price agent | the mid-price (none while a side of the book is empty) | the volatility agent, the trend agent, the analysis | the mid-price series in the loop |
  | volatility agent | the recent volatility and its ratio R to the long-run level (D39) | the volatility providers | the measuring part of `VolatilityGauge` |
  | trend agent | each momentum order's predicted price move | the momentum traders | the trend reader and memory of mid-prices in the loop |
  | event recorder | every trade in the step, in order: its price and the mid-price just before it | the event summariser, the analysis | the trade recording in the loop |
  | event summariser | summaries of the trade prices over a block of time (first, last, median, mean); the block is a setting, 1 step by default | the analysis | the per-step trade summaries in the loop |

- **Decided: the volatility agent only measures.** It publishes R. Turning R into the providers'
  mean entry depth (the "widen" and "linear" forms and the 1-tick floor, D39) moves to the volatility
  providers, as it is their rule for placing orders.
- **Decided: the mid-price has its own agent,** rather than being one of the queue agent's outputs,
  so that each agent measures one thing.
- **Decided: the event recorder listens during the step.** The order of the trades in a step, and the
  mid-price before each, are gone by the end of the step, so the recorder takes each trade from the
  book as it happens and hands over the step's events at the end of the step, like the other agents.
  It can later also record new orders and cancellations. The event summariser works only from the
  recorder's log, so results over other blocks (for example 12 steps, or 12 trades) need no change to
  the simulation.
- **Decided: agents acting during a step still read the book directly.** A provider placing an order
  reads the best price or mid-price at that moment, and a taker trades against the book as it is. This
  is an agent looking at the market when it acts, as real traders read the live quotes from the
  exchange, not a measure over time. A live price agent would have to be updated at each of the
  roughly 90 events of a step and would only hold a copy of what the book already holds, so the book
  stays the live source. Reading the end-of-step measure instead would change both the behaviour and
  the results.
- **Decided: the order at the end of a step.** After all trading (and any shock, Poisson trader or
  news): the event recorder closes the step, then the queue agent, the mid-price agent, the volatility
  agent, the trend agent and the event summariser observe, in that order, so each reads up-to-date
  measures. This is where the gauge and the momentum memory are updated now, so the timing does not
  change.
- **Decided: the results stay the same.** `SimulationResult` keeps its fields, filled from the
  measurement agents, so no analysis code changes, and the existing `record_*` settings choose which
  agents are switched on. The stylised-fact statistics stay in `analysis/`; they are worked out after
  a run from what the agents recorded.
- **Checks.** Whole runs before and after the reorganisation must be identical for the paper's model,
  Eq. 4, the volatility providers, order splitting, placement, value traders and momentum traders.
- **Implementation** (`abm/measurement_agents.py`; `tests/test_measurement_agents.py`):
  - `QueueAgent`, `MidPriceAgent`, `VolatilityAgent`, `TrendAgent`, `EventRecorder` and
    `EventSummariser`, each with an `observe(book, step)` called at the end of every step, in the
    order above. The simulation loop builds them, calls them, and fills `SimulationResult` from them.
  - The queue agent's level-by-level snapshot of the whole book (`keep_levels`) is off by default,
    since no agent reads it yet and taking it every step is slow; the rest of what it publishes is
    cheap and always available.
  - The volatility agent is the measuring part of the old `VolatilityGauge`; the depth rule is now
    `volatility_depth` in `abm/volatility_provider.py` (moved to `abm/agents/volatility_provider.py` on
    8 December 2026). `VolatilitySettings` keeps all the settings:
    measure, k, window, memory and long_memory are the agent's; form and coupling are the providers'.
  - The trend agent publishes its moves at the end of a step, and the momentum traders use them in
    the next step, as before. `TrendReader` moved into `abm/measurement_agents.py` (still importable
    from `abm/agents.py`; on 8 December 2026 `abm/agents.py` was split into the folder `abm/agents/`,
    and `TrendReader` is now imported only from `abm/measurement_agents.py`). The momentum traders'
    typical size of a signal stays with them, as part of their decision.
  - `run_simulation(trade_summary_block=...)` sets the event summariser's block (1 step by default).
  - What stays in the simulation loop: the step-by-step state of the trading agents and of the outside
    processes (q(t), λ(t), the true value, news, the Poisson trader and the shock), which are not
    measurements of the book.
    (In D48 these outside processes moved out of the loop into `abm/step_processes.py`, and the momentum
    traders' typical size and buy chance into `MomentumBuyChances` in `abm/agents/momentum_trader.py`;
    see `docs/simulation/decisions.md`.)
- **Checked** (30 November 2026): every field of `SimulationResult` is identical before and after for 15
  setups: the paper's model (both methods, with and without recording), Eq. 4, three volatility
  provider setups (one with the per-agent method), order splitting with fixed-depth and with
  volatility providers, placement (both rules), value traders with news, the Poisson trader and a
  shock, momentum traders (with value traders, per-agent method), and mixed agent types. The
  fingerprints recorded before the rewrite are kept in `tests/test_measurement_agents.py`.
