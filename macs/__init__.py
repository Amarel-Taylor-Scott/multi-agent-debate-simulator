"""Multi-agent consensus simulator.

A small, dependency-free library that simulates N agents with deterministic
role policies passing messages in rounds until they reach consensus, hit a
loop, or exhaust a maximum number of rounds.
"""

from .simulator import (
    Agent,
    Message,
    ConsensusResult,
    Simulator,
    RolePolicy,
    echo_policy,
    leader_policy,
    compromise_policy,
    stubborn_policy,
)

__all__ = [
    "Agent",
    "Message",
    "ConsensusResult",
    "Simulator",
    "RolePolicy",
    "echo_policy",
    "leader_policy",
    "compromise_policy",
    "stubborn_policy",
]

__version__ = "0.1.0"