"""Core simulator: agents, policies, rounds, and consensus detection."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, List, Optional


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Message:
    """A single message broadcast by an agent in a round.

    Attributes:
        round_index: 0-based index of the round in which it was sent.
        sender: name of the sending agent.
        content: the message content (a short string).
    """

    round_index: int
    sender: str
    content: str





@dataclass
class ConsensusResult:
    """Outcome of a simulation run.

    Attributes:
        reached: True if all agents agreed on a single content value.
        reason: one of "consensus", "loop", "max_rounds".
        rounds: number of rounds actually executed.
        final_contents: mapping of agent name -> final stated content.
        history: list of all messages, in order.
        loop_round: if a loop was detected, the round at which the state
            repeated an earlier state (None otherwise).
        consensus_value: the agreed content if reached, else None.
    """

    reached: bool
    reason: str
    rounds: int
    final_contents: dict
    history: List[Message] = field(default_factory=list)
    loop_round: Optional[int] = None
    consensus_value: Optional[str] = None


# ---------------------------------------------------------------------------
# Role policies
# ---------------------------------------------------------------------------


# A policy is a pure function: (own_last_content, seen_contents) -> new_content.
# `seen_contents` is the list of all contents broadcast in the previous round
# (including the agent's own), in agent order. Determinism is required.
RolePolicy = Callable[[Optional[str], List[str]], str]


def echo_policy(own: Optional[str], seen: List[str]) -> str:
    """Echo the most common content seen last round; fall back to own/first.

    Args:
        own: The agent's current content. May be None if never set, or empty.
        seen: Contents broadcast by all agents in the previous round.
              Empty on the first round (round 0).

    Returns:
        The most frequent content in `seen`. If multiple contents are tied,
        the one that appeared first in `seen` wins (deterministic tie-breaking).
        If `seen` is empty, returns `own` if non-empty, otherwise "".

    Behavior with edge cases:
        - If `seen` is empty (round 0): returns `own` if non-empty, else "".
        - Ties are resolved by first occurrence in `seen`, making the policy
          deterministic regardless of dictionary iteration order.
    """

    if not seen:
        return own if own is not None else ""
    counts: dict = {}
    first_index: dict = {}
    for i, c in enumerate(seen):
        counts[c] = counts.get(c, 0) + 1
        if c not in first_index:
            first_index[c] = i
    best = max(counts, key=lambda c: (counts[c], -first_index[c]))
    return best


def leader_policy(own: Optional[str], seen: List[str]) -> str:
    """A leader never changes its mind once it has spoken.

    Args:
        own: The agent's current content. May be None if never set, or empty.
        seen: Contents broadcast by all agents in the previous round.
              Empty on the first round (round 0). Ignored by this policy.

    Returns:
        Always returns `own` if non-empty, otherwise "leader" as a default.
        The policy never adopts any content from `seen`.

    Behavior with edge cases:
        - If `own` is None or empty, returns "leader" as a fallback value.
        - The `seen` parameter is ignored; this agent never changes regardless
          of what others say.
    """

    return own if own is not None else "leader"


def compromise_policy(own: Optional[str], seen: List[str]) -> str:
    """Move toward the majority, but only if a clear majority (>half) exists.

    Otherwise keep the current opinion. Deterministic and stable.

    Args:
        own: The agent's current content. May be None if never set, or empty.
        seen: Contents broadcast by all agents in the previous round.
              Empty on the first round (round 0).

    Returns:
        If a clear majority (>50%) exists in `seen`, returns that majority.
        Otherwise returns `own` (or a default if `own` is None/empty).

    Behavior with edge cases:
        - If `seen` is empty (round 0): returns `own` if non-empty, else "compromise".
        - A "clear majority" requires n * 2 > len(seen), meaning strictly more
          than half, not just a plurality.
        - If `own` is None and no majority exists, returns seen[0] if non-empty.
    """

    if not seen:
        return own if own is not None else "compromise"
    counts: dict = {}
    for c in seen:
        counts[c] = counts.get(c, 0) + 1
    majority = None
    for c, n in counts.items():
        if n * 2 > len(seen):
            majority = c
            break
    if majority is not None:
        return majority
    return own if own is not None else seen[0]


def stubborn_policy(own: Optional[str], seen: List[str]) -> str:
    """Never change: always restate the initial opinion.

    Args:
        own: The agent's current content. May be None if never set, or empty.
        seen: Contents broadcast by all agents in the previous round.
              Empty on the first round (round 0). Ignored by this policy.

    Returns:
        Always returns `own` if non-empty, otherwise "stubborn" as a default.
        The policy never adopts any content from `seen`.

    Behavior with edge cases:
        - If `own` is None or empty, returns "stubborn" as a fallback value.
        - The `seen` parameter is ignored; this agent never changes regardless
          of what others say.
    """

    return own if own is not None else "stubborn"


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class Agent:
    """An agent with a name, an initial opinion, and a deterministic policy.

    Args:
        name: Unique identifier for this agent. Must be a non-empty string
              (whitespace-only strings are also rejected).
        initial: The agent's initial opinion/content. Must be a string
                 (can be empty, but not None).
        policy: The decision function that determines content for each round.

    Raises:
        ValueError: If name is None, empty, or whitespace-only, or if initial is None.
    """

    def __init__(self, name: str, initial: str, policy: RolePolicy) -> None:
        if not name or not name.strip():
            raise ValueError("Agent name must be a non-empty string")
        if initial is None:
            raise ValueError("Agent initial content must not be None")
        self.name = name
        self.initial = initial
        self.policy = policy
        # Seed the agent with its initial opinion so that round 0 broadcasts
        # the initial value (policies receive `own` = initial on the first
        # round, never None).
        self.current: Optional[str] = initial

    def decide(self, seen: List[str]) -> str:
        """Apply the policy to produce this round's content and remember it."""

        self.current = self.policy(self.current, seen)
        return self.current

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Agent(name={self.name!r}, current={self.current!r})"


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------


class Simulator:
    """Run rounds of message passing until consensus, loop, or max_rounds.

    Consensus is reached when every agent's stated content in a round is
    identical. A loop is detected when the full round state (the tuple of all
    agents' contents in agent order) repeats a state seen in an earlier round.
    """

    def __init__(
        self,
        agents: List[Agent],
        max_rounds: int = 20,
        consensus_check: Optional[Callable[[List[str]], bool]] = None,
    ) -> None:
        if not agents:
            raise ValueError("Simulator requires at least one agent")
        if max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        self.agents = list(agents)
        self.max_rounds = max_rounds
        self.consensus_check = consensus_check or self._unanimous

    @staticmethod
    def _unanimous(contents: List[str]) -> bool:
        return len(set(contents)) == 1

    @staticmethod
    def _state_key(contents: List[str]) -> str:
        h = hashlib.sha1()
        for c in contents:
            h.update(c.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def run(self) -> ConsensusResult:
        history: List[Message] = []
        seen_states: dict = {}  # state_key -> round_index
        final_contents: dict = {}
        consensus_value: Optional[str] = None
        loop_round: Optional[int] = None
        reason = "max_rounds"
        reached = False
        rounds_executed = 0

        for r in range(self.max_rounds):
            # Each agent observes the previous round's contents (empty on r=0).
            prev_contents = [a.current for a in self.agents] if r > 0 else []
            round_contents: List[str] = []
            for agent in self.agents:
                content = agent.decide(prev_contents)
                round_contents.append(content)
                history.append(
                    Message(round_index=r, sender=agent.name, content=content)
                )

            rounds_executed = r + 1
            final_contents = {a.name: a.current for a in self.agents}

            # Consensus?
            if self.consensus_check(round_contents):
                reached = True
                reason = "consensus"
                consensus_value = round_contents[0]
                break

            # Loop detection on the full round state.
            key = self._state_key(round_contents)
            if key in seen_states:
                reason = "loop"
                loop_round = seen_states[key]
                break
            seen_states[key] = r

        return ConsensusResult(
            reached=reached,
            reason=reason,
            rounds=rounds_executed,
            final_contents=final_contents,
            history=history,
            loop_round=loop_round,
            consensus_value=consensus_value,
        )