"""
The trading agents, one file per kind:

    base.py                what every trading agent shares (its turn, act) and the Conditions (D48)
    preis.py               the paper's liquidity providers and takers, and agent types (speed, order size)
    value_trader.py        value traders (D28)
    momentum_trader.py     momentum traders (D31)
    volatility_provider.py providers whose entry depth follows the volatility (D39)
    order_splitting.py     takers that split hidden large orders (D42)
    placement.py           providers that place orders from the best price (D45)

Import each agent from its own file, e.g. `from abm.agents.preis import LiquidityProvider`.
The agents that only measure are in abm/measurement_agents.py (D47).
"""

# Saved result files from before the move (results/shock) store AgentType as abm.agents.AgentType.
# This import lets Python find it there, so those files still open. New code imports it from preis.
from abm.agents.preis import AgentType  # noqa: F401
