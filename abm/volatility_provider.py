"""
Stand-in only: the volatility providers moved to abm/agents/volatility_provider.py.

Saved result files from before the move (results/volatility_sweep) store VolatilitySettings as
abm.volatility_provider.VolatilitySettings. This import lets Python find it there, so those files still
open. New code imports from abm.agents.volatility_provider.
"""
from abm.agents.volatility_provider import VolatilitySettings  # noqa: F401
