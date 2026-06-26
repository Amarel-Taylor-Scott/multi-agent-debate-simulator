"""Command-line interface for the multi-agent consensus simulator."""

from __future__ import annotations

import argparse
import sys
from typing import List

from .simulator import (
    Agent,
    Simulator,
    echo_policy,
    leader_policy,
    compromise_policy,
    stubborn_policy,
)

_POLICIES = {
    "echo": echo_policy,
    "leader": leader_policy,
    "compromise": compromise_policy,
    "stubborn": stubborn_policy,
}


def _parse_agents(specs: List[str]) -> List[Agent]:
    """Parse agent specs of the form 'name:initial:policy'."""

    agents: List[Agent] = []
    for spec in specs:
        parts = spec.split(":")
        if len(parts) != 3:
            raise SystemExit(
                f"Invalid agent spec {spec!r}; expected 'name:initial:policy'"
            )
        name, initial, policy_name = parts
        if policy_name not in _POLICIES:
            raise SystemExit(
                f"Unknown policy {policy_name!r}; choose from "
                f"{sorted(_POLICIES)}"
            )
        agents.append(Agent(name, initial, _POLICIES[policy_name]))
    return agents


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="macs",
        description="Simulate N agents reaching consensus (or not).",
    )
    parser.add_argument(
        "--agent",
        action="append",
        required=True,
        metavar="NAME:INITIAL:POLICY",
        help="One agent spec. POLICY in {echo,leader,compromise,stubborn}.",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=20,
        help="Maximum number of rounds (default: 20).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print every message in the history.",
    )
    args = parser.parse_args(argv)

    agents = _parse_agents(args.agent)
    sim = Simulator(agents, max_rounds=args.max_rounds)
    result = sim.run()

    if args.verbose:
        for m in result.history:
            print(f"round {m.round_index}: {m.sender}: {m.content}")
        print("-" * 40)

    print(f"reached:    {result.reached}")
    print(f"reason:     {result.reason}")
    print(f"rounds:     {result.rounds}")
    print(f"final:      {result.final_contents}")
    if result.consensus_value is not None:
        print(f"consensus:  {result.consensus_value}")
    if result.loop_round is not None:
        print(f"loop_round: {result.loop_round}")
    return 0 if result.reached else 1


if __name__ == "__main__":
    sys.exit(main())