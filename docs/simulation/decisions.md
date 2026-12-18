# Decisions: the simulation loop

Decisions about how the simulation loop is laid out (`abm/simulation.py` and the files it uses).
Earlier decisions are in `docs/decisions.md` (D1–D37), `docs/volatility_provider/decisions.md`
(D38–D40, D46), `docs/takers/decisions.md` (D41–D44), `docs/providers/decisions.md` (D45) and
`docs/measurement_agents/decisions.md` (D47); numbers carry on from there, so every D number stays
unique.

**[Assumed]** = own choice · **[Checked]** = verified against theory or tests · **[Open]** = not yet decided.

---

**D48. One way for every trading agent to act; the step processes out of the loop. [Assumed, Checked]**
- **Why.** A review of the code (8–18 December 2026) found that adding one feature meant editing
  about seven places in `run_simulation`: a parameter, its description, a check, the building of the
  agents, a branch in the loop, a result field and the line that fills it. Three causes:
  - each kind of trading agent took different inputs (`submit(book, t, fallback_price, rng, lambda_)`
    for providers, `(book, t, rng, q_taker)` for takers, `(book, t, reference)` for value traders,
    `(book, t, buy_probability, rng)` for momentum traders), so the loop checked the kind of every
    agent, once for each of the two methods;
  - the choice of who acts and the acting itself were written together, three times;
  - q(t), λ(t), the true value, news, the shock, the Poisson trader and the momentum traders' buy
    chances were each written into the loop.
  The supervisor meeting before Christmas also asked for the algorithmic response to changing
  conditions, with as few assumptions and as closed a system as possible. That needs what each agent
  responds to, and every input from outside the market, to be visible in one place.
- **Decided: a reorganisation only.** Every run stays exactly the same, as in D47. New behaviour
  comes in later decisions.
- **Decided: one way to act.** Every trading agent shares a base (`TradingAgent`): its speed and order
  size (D27), its turn, and its `rate` (α for providers, μ for the others). The simulation only calls
  two methods on it:
  - `takes_turn(t, rng)`: on its turn, a coin with chance `rate` (the per-agent method);
  - `act(book, t, conditions, rng)`: place its order. It returns the result of a market order, or
    nothing for a limit order, so the loop counts unfilled market orders the same way for every kind.
  Each kind keeps its own `submit`, with inputs named for that kind, for use on its own and in tests.
- **Decided: the Conditions.** What the simulation tells the trading agents at a step, apart from the
  book itself, is one object, filled at the start of the step and the same for the whole step:

  | part | set by | read by |
  |---|---|---|
  | start price p0 | the simulation | providers (before the book has a mid-price) |
  | q(t) | the taker flow | takers |
  | λ(t) | Eq. 4 or the volatility rule | providers |
  | true value | the true value | value traders |
  | momentum buy chances | the momentum rule | momentum traders |

  Agents still read the book directly when they act (D47).
- **Decided: who acts is chosen apart from how they act.** A step has two phases in which trading
  agents act: the providers, then the takers with the value and momentum traders. A `Phase` chooses
  which agents act (fast or per-agent method); the loop then calls `act` on each.
- **Decided: the order of the random numbers stays as it was.** It has two details that look
  arbitrary but are kept, so that runs stay the same:
  - fast method: the acting agents of the takers' phase are shuffled into one random order only when
    there are value or momentum traders;
  - per-agent method: the takers' phase is shuffled before the coins are flipped only when there are
    value traders, momentum traders or splitters.
  Changing them would give runs that are statistically the same but no longer reproduce earlier
  results exactly.
- **Decided: step processes.** Everything else that happens once per step, apart from cancellation
  and the measurement agents, is a step process with two calls: one at the start of the step, which
  fills its part of the Conditions, and one after the takers. Two kinds:
  - inputs from outside the market, which do not depend on the price: the taker flow q(t) (Fig. 3),
    the true value (D30), news (D32), the shock and the Poisson trader (D34);
  - rules that turn the state of the market into what agents are told: Eq. 4 (Fig. 4), the volatility
    providers' depth (D39) and the momentum traders' buy chances (D31).
  The first list is every input from outside the market in the model, in one place.
- **Decided: the order of a step:**
  0. the step processes fill the Conditions: true value, news, q(t), λ(t), momentum buy chances
     (λ(t) after q(t), since Eq. 4 reads it);
  1. providers act;
  2. cancellation;
  3. takers, value traders and momentum traders act;
  4. the step processes move on: the true value's step, news, q(t), the shock, the Poisson trader
     (the true value's step before q(t)'s, since both draw from the main random numbers);
  5. the measurement agents observe (D47).
  The momentum buy chances were worked out after the cancellations before D48; they use no random
  numbers and read only what the trend agent published at the end of the step before, so working
  them out at the start of the step changes nothing.
- **Decided: the momentum rule stays with the momentum traders.** The typical size of a signal and the
  buy chance (D31) move out of the loop into `MomentumBuyChances` in the momentum traders' file, as
  their decision rule (D47). A step process only hands it the trend agent's moves.
- **Decided: random numbers are always passed in.** Before D48 an agent given no random number
  generator used Python's unseeded global one, so a run could silently not repeat. The simulation
  always passed one; now the agents require it.
- **Not changed.** The parameters of `run_simulation` (some features are still loose parameters, the
  newer ones settings objects; grouping them changes every call in `experiments/`, so it is a later
  step), `SimulationResult`, and the building of the agents.
- **Implementation:**
  - `abm/agents/base.py`: `TradingAgent`, `Conditions`, `is_turn` (still importable from
    `abm/agents/preis.py`). Every agent in `abm/agents/` has `rate` and `act`; `maybe_submit` is
    `takes_turn`, then `submit`.
  - `abm/turns.py`: `Phase`, `acting_agents` and `_turn_lists` (moved from `abm/simulation.py`).
  - `abm/step_processes.py`: `TakerFlow`, `TrueValue`, `News`, `ShockOrder`, `PoissonTrader`,
    `Eq4Depth`, `VolatilityDepth`, `MomentumChances`, and `SHOCK_AGENT_ID` and `POISSON_AGENT_ID`
    (still importable from `abm/simulation.py`). `Shock` stays in `abm/simulation.py` as the setting.
  - `abm/agents/momentum_trader.py`: `MomentumBuyChances`.
  - `abm/simulation.py`: builds the agents, the phases and the processes, then runs the loop above.
  - Adding a kind of trading agent now means a class with `rate` and `act` and its place in a phase;
    adding a step process means a class with its two calls and its place in the list.
- **Checked** (18 December 2026): every field of `SimulationResult` is identical before and after for
  26 setups: the 15 of D47 (`tests/test_measurement_agents.py`) and 11 more recorded before the change
  (`tests/test_step_loop.py`): the per-agent method with Eq. 4, splitting, placement, and value traders
  with news, the Poisson trader and a shock; mixed agent types with the per-agent method; every taker a
  value trader (both methods) or a momentum trader; value and momentum traders with mixed types; the
  taker flow with volatility providers, mixed types and a shock; and value traders whose true value
  does not move. `tests/test_step_loop.py` also checks that each kind of agent reads its own part of
  the Conditions, that a phase chooses exactly the agents on their turn at the right rate, and Eq. 4,
  the taker flow, the shock and the momentum buy chances against hand-worked values.
