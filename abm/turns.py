"""
Which trading agents act in each step (D48).

A step has two parts in which trading agents act: the providers, then the takers together with the
value and momentum traders. Each part is a Phase. A phase only chooses WHO acts; every agent then acts
in the same way, through act (abm/agents/base.py).

The simulation has two methods of choosing, with the same distribution of outcomes:
  "agents"  each agent flips its own coin (takes_turn) in turn, and acts at once if it comes up.
  "fast"    for each group and type of agent whose turn it is, the number that act is drawn from a
            Binomial, then that many are picked at random. All the choosing is done before anyone acts.

The order in which random numbers are drawn is kept exactly as it was before D48, so every run is the
same as before. That order has two details that look arbitrary but must stay:
  - fast method: the acting agents of a phase are shuffled into one random order only when the phase
    has value or momentum traders (`shuffle_fast`); with several agent types in one group, that group's
    acting agents are always shuffled (in acting_agents).
  - per-agent method: the agents of a phase are shuffled before the coins are flipped only for the
    takers' phase with value traders, momentum traders or splitters (`shuffle_per_agent`).
"""
from __future__ import annotations

import random
from typing import Dict, Iterator, List, Sequence

from abm.agents.base import TradingAgent


def _turn_lists(agents: Sequence[TradingAgent]) -> List[List[List[int]]]:
    """For the fast method: which agents get their chance on which steps.

    One entry per agent type. Each entry is a list of `interval` lists of agent indices: entry[r]
    holds the agents of that type whose turn comes on the steps t with t % interval == r."""
    by_type: Dict[tuple, List[List[int]]] = {}
    for index, agent in enumerate(agents):
        lists = by_type.setdefault((agent.interval, agent.size), [[] for _ in range(agent.interval)])
        lists[-agent.offset % agent.interval].append(index)    # (t + offset) % interval == 0
    return list(by_type.values())


def acting_agents(turns: List[List[List[int]]], t: int, probability: float, rng: random.Random) -> List[int]:
    """Fast method: the indices of the agents that act in step t. For each type, take the agents whose
    turn it is, draw how many of them act from a Binomial, and pick that many at random."""
    acting: List[int] = []
    for lists in turns:
        on_turn = lists[t % len(lists)]
        if on_turn:
            # rng.sample(population, k) picks k different elements, without replacement
            acting += [on_turn[j] for j in rng.sample(range(len(on_turn)),
                                                      rng.binomialvariate(len(on_turn), probability))]
    if len(turns) > 1:
        rng.shuffle(acting)     # so that no type always goes first within a step
    return acting


class Phase:
    """The trading agents of one part of a step, in groups (for example takers, value traders,
    momentum traders), and the choice of which of them act at each step.

    Every agent of a group has the same rate (alpha or mu). The groups are kept in the order given,
    which is part of the order of the random numbers."""

    def __init__(self, groups: Sequence[Sequence[TradingAgent]], fast: bool, rng: random.Random,
                 shuffle_fast: bool = False, shuffle_per_agent: bool = False):
        self.groups = [list(group) for group in groups]
        for group in self.groups:
            if len({agent.rate for agent in group}) > 1:
                raise ValueError("every agent of a group must have the same rate")
        self.turns = [_turn_lists(group) for group in self.groups]
        self.fast = fast
        self.rng = rng
        self.shuffle_fast = shuffle_fast
        self.shuffle_per_agent = shuffle_per_agent

    def acting(self, t: int) -> Iterator[TradingAgent]:
        """The agents that act in step t, in the order they act. With the per-agent method each coin
        is flipped just before that agent would act (so after the agent before it has acted), as
        this is a generator."""
        rng = self.rng
        if self.fast:
            chosen: List[TradingAgent] = []
            for group, turns in zip(self.groups, self.turns):
                if group:
                    chosen += [group[i] for i in acting_agents(turns, t, group[0].rate, rng)]
            if self.shuffle_fast:
                rng.shuffle(chosen)
            yield from chosen
        else:
            everyone = [agent for group in self.groups for agent in group]
            if self.shuffle_per_agent:
                rng.shuffle(everyone)
            for agent in everyone:
                if agent.takes_turn(t, rng):
                    yield agent
