# Docs: which file is which

**Current**

| File | What it holds |
|---|---|
| [`project_plan.md`](project_plan.md) | The project aim, where things stand, open questions and next steps |
| [`changelog.md`](changelog.md) | What has been done, in order, with the earlier aims |
| [`paper_model.md`](paper_model.md) | The model as Preis et al. (2006) define it (P numbers) |
| [`decisions.md`](decisions.md) | Decisions D1–D37: choices made where the paper is unclear, and for Phase 2 up to the E-mini comparison |
| [`volatility_provider/decisions.md`](volatility_provider/decisions.md) | Decisions D38–D40 and D46: trialling agents one at a time, the volatility provider, its trial results, the mean entry depth trial, and the volatility providers with splitting takers |
| [`takers/decisions.md`](takers/decisions.md) | Decisions D41–D44: the liquidity takers' order flow, the autocorrelation of trade signs, order splitting, the per-trade mid-price and the response function |
| [`providers/decisions.md`](providers/decisions.md) | Decisions D45 on: where the liquidity providers place their orders |
| [`measurement_agents/decisions.md`](measurement_agents/decisions.md) | Decisions D47 on: every measure in the model as an agent of its own, and the quote recorded with each trade (D49) |
| [`simulation/decisions.md`](simulation/decisions.md) | Decisions D48 on: how the simulation loop is laid out (one way for every trading agent to act, the step processes) |
| [`queue_dynamics/decisions.md`](queue_dynamics/decisions.md) | Decisions D50 on: how the queues at the best prices change, in the E-mini and the model, and the agents' response to them |
| [`validation/`](validation/README.md) | The checks and numbers behind the decisions, and the comparison with the paper, one file per part. Section numbers run across the files; its `README.md` lists which file holds each |
| [`figures/`](figures/) | The reproduced Figs. 2–4 shown in the main README |

D numbers run through the whole project: D1–D37 in `decisions.md`, then on in the decisions file of
each part (one folder per part, from D38).

**History**

| File | What it holds |
|---|---|
| [`archive/phase2_plan.md`](archive/phase2_plan.md) | The draft plan for Phase 2 from October 2026, superseded by `project_plan.md` |

How to run the code, and the layout of the repository, are in the main [`README.md`](../README.md).
