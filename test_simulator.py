"""Tests for the multi-agent consensus simulator.

Uses only ``unittest`` and plain ``assert`` so the file collects and passes
under both ``python3 -m unittest discover`` and ``python3 -m pytest -q``.
"""

import unittest

from macs import (
    Agent,
    Simulator,
    echo_policy,
    leader_policy,
    compromise_policy,
    stubborn_policy,
)
from macs.simulator import Message


class TestPolicies(unittest.TestCase):
    def test_echo_adopts_majority(self):
        assert echo_policy(None, []) == ""
        assert echo_policy("red", ["red", "red", "blue"]) == "red"
        assert echo_policy("blue", ["red", "red", "blue"]) == "red"

    def test_echo_tiebreak_is_deterministic(self):
        # Two contents tied 1-1; first occurrence wins.
        assert echo_policy("x", ["a", "b"]) == "a"
        assert echo_policy("x", ["b", "a"]) == "b"

    def test_leader_never_changes(self):
        assert leader_policy(None, []) == "leader"
        assert leader_policy("red", ["blue", "blue"]) == "red"

    def test_compromise_needs_clear_majority(self):
        # No majority (1-1-1) -> keep own.
        assert compromise_policy("red", ["red", "blue", "green"]) == "red"
        # Clear majority (2 of 3) -> adopt it.
        assert compromise_policy("red", ["blue", "blue", "red"]) == "blue"

    def test_stubborn_never_moves(self):
        assert stubborn_policy(None, []) == "stubborn"
        assert stubborn_policy("red", ["blue", "blue", "blue"]) == "red"


class TestConsensusGroup(unittest.TestCase):
    """A group that should reach consensus."""

    def test_reaches_consensus(self):
        agents = [
            Agent("a", "red", echo_policy),
            Agent("b", "red", echo_policy),
            Agent("c", "blue", echo_policy),
        ]
        result = Simulator(agents, max_rounds=20).run()
        assert result.reached is True
        assert result.reason == "consensus"
        assert result.consensus_value == "red"
        # Round 0 broadcasts initials (red, red, blue) -> not unanimous.
        # Round 1: everyone echoes the majority -> red. So consensus at round 1.
        assert result.rounds == 2
        # Every agent ended on the consensus value.
        for v in result.final_contents.values():
            assert v == "red"

    def test_compromise_group_reaches_consensus(self):
        agents = [
            Agent("a", "red", compromise_policy),
            Agent("b", "red", compromise_policy),
            Agent("c", "red", compromise_policy),
            Agent("d", "blue", compromise_policy),
        ]
        result = Simulator(agents, max_rounds=20).run()
        assert result.reached is True
        assert result.reason == "consensus"
        assert result.consensus_value == "red"


class TestLoopDetection(unittest.TestCase):
    """A group that loops forever (detected)."""

    def test_loop_is_detected(self):
        # Two stubborn agents with different opinions never change, so the
        # round state ("red","blue") repeats immediately -> loop detected.
        agents = [
            Agent("a", "red", stubborn_policy),
            Agent("b", "blue", stubborn_policy),
        ]
        result = Simulator(agents, max_rounds=20).run()
        assert result.reached is False
        assert result.reason == "loop"
        assert result.loop_round is not None
        # The state first seen at round 0 repeats at round 1.
        assert result.loop_round == 0
        # We should not have run all max_rounds.
        assert result.rounds < 20

    def test_loop_with_leader(self):
        # A leader that holds + a stubborn agent that holds -> fixed state
        # repeats, detected as a loop rather than running to max_rounds.
        agents = [
            Agent("a", "red", stubborn_policy),
            Agent("b", "blue", leader_policy),
        ]
        result = Simulator(agents, max_rounds=10).run()
        assert result.reason == "loop"
        assert result.reached is False
        assert result.rounds < 10


class TestMaxRounds(unittest.TestCase):
    """A group that hits max_rounds without consensus or a detected loop."""

    def test_hits_max_rounds(self):
        # Two agents that alternate out of phase: their round states cycle
        # ["odd","even"] -> ["even","odd"] -> ["odd","even"] ... so a loop
        # WOULD eventually be detected, but with max_rounds=2 we stop after
        # round 1, before any repeat or consensus -> reason "max_rounds".
        def alternator(own, seen):
            # Flip between two values each round, never agreeing with partner.
            return "even" if own != "even" else "odd"

        agents = [
            Agent("a", "even", alternator),
            Agent("b", "odd", alternator),
        ]
        result = Simulator(agents, max_rounds=2).run()
        assert result.reached is False
        assert result.reason == "max_rounds"
        assert result.rounds == 2
        assert result.consensus_value is None
        # They never agreed within the budget.
        assert result.final_contents["a"] != result.final_contents["b"]

    def test_max_rounds_one(self):
        agents = [
            Agent("a", "red", stubborn_policy),
            Agent("b", "blue", stubborn_policy),
        ]
        # With a single round, no prior state exists to repeat, so we just
        # stop after round 0 without consensus -> max_rounds.
        result = Simulator(agents, max_rounds=1).run()
        assert result.reason == "max_rounds"
        assert result.rounds == 1
        assert result.reached is False


class TestHistoryAndStructure(unittest.TestCase):
    def test_history_records_every_message(self):
        agents = [
            Agent("a", "red", echo_policy),
            Agent("b", "red", echo_policy),
            Agent("c", "blue", echo_policy),
        ]
        result = Simulator(agents, max_rounds=20).run()
        # Two rounds (initials, then echo) -> 2 rounds * 3 agents = 6 messages.
        assert len(result.history) == 6
        assert all(isinstance(m, Message) for m in result.history)
        # Round 0 messages are the initials, in agent order.
        round0 = [m for m in result.history if m.round_index == 0]
        assert [m.sender for m in round0] == ["a", "b", "c"]
        assert [m.content for m in round0] == ["red", "red", "blue"]
        # Round 1 messages are all "red".
        round1 = [m for m in result.history if m.round_index == 1]
        assert [m.content for m in round1] == ["red", "red", "red"]

    def test_history_grows_with_rounds(self):
        agents = [
            Agent("a", "red", stubborn_policy),
            Agent("b", "blue", stubborn_policy),
        ]
        result = Simulator(agents, max_rounds=1).run()
        assert len(result.history) == 2  # one round, two agents

    def test_empty_agents_rejected(self):
        try:
            Simulator([], max_rounds=5)
        except ValueError:
            pass
        else:
            raise AssertionError("Simulator([], ...) should raise ValueError")

    def test_invalid_max_rounds_rejected(self):
        agents = [Agent("a", "red", echo_policy)]
        try:
            Simulator(agents, max_rounds=0)
        except ValueError:
            pass
        else:
            raise AssertionError("max_rounds=0 should raise ValueError")

    def test_custom_consensus_check(self):
        # Consensus defined as "everyone says the same OR everyone said
        # 'done'". This lets us stop early on a non-unanimous round.
        agents = [
            Agent("a", "done", stubborn_policy),
            Agent("b", "done", stubborn_policy),
        ]
        sim = Simulator(
            agents,
            max_rounds=5,
            consensus_check=lambda contents: set(contents) == {"done"},
        )
        result = sim.run()
        assert result.reached is True
        assert result.reason == "consensus"
        assert result.consensus_value == "done"


class TestDeterminism(unittest.TestCase):
    def test_repeated_runs_are_identical(self):
        def build():
            return [
                Agent("a", "red", echo_policy),
                Agent("b", "blue", echo_policy),
                Agent("c", "blue", echo_policy),
                Agent("d", "green", compromise_policy),
            ]

        r1 = Simulator(build(), max_rounds=15).run()
        r2 = Simulator(build(), max_rounds=15).run()
        assert r1.reached == r2.reached
        assert r1.reason == r2.reason
        assert r1.rounds == r2.rounds
        assert r1.final_contents == r2.final_contents
        assert [m.content for m in r1.history] == [m.content for m in r2.history]


class TestAgentValidation(unittest.TestCase):
    """Test that Agent class validates its inputs correctly."""

    def test_agent_requires_nonempty_name(self):
        """Empty or whitespace-only names should raise ValueError."""
        with self.assertRaises(ValueError):
            Agent("", "red", echo_policy)
        with self.assertRaises(ValueError):
            Agent("   ", "red", echo_policy)

    def test_agent_requires_nonnull_initial(self):
        """Initial content must not be None."""
        with self.assertRaises(ValueError):
            Agent("a", None, echo_policy)

    def test_agent_allows_empty_initial(self):
        """Empty string as initial content is valid."""
        agent = Agent("a", "", echo_policy)
        assert agent.initial == ""
        assert agent.current == ""

    def test_agent_allows_any_nonempty_name(self):
        """Any non-empty string is valid as a name."""
        for name in ["agent1", "x", "Alice", "Bob_123"]:
            agent = Agent(name, "red", echo_policy)
            assert agent.name == name


class TestPolicyEdgeCases(unittest.TestCase):
    """Test policy behavior with edge cases mentioned in documentation."""

    def test_echo_with_empty_seen_and_none_own(self):
        """echo_policy(None, []) should return empty string."""
        assert echo_policy(None, []) == ""

    def test_echo_with_empty_seen_and_empty_own(self):
        """echo_policy('', []) should return empty string."""
        assert echo_policy("", []) == ""

    def test_leader_with_none_own(self):
        """leader_policy(None, []) should return 'leader' as fallback."""
        assert leader_policy(None, []) == "leader"

    def test_compromise_with_empty_seen_and_none_own(self):
        """compromise_policy(None, []) should return 'compromise' as fallback."""
        assert compromise_policy(None, []) == "compromise"

    def test_stubborn_with_none_own(self):
        """stubborn_policy(None, []) should return 'stubborn' as fallback."""
        assert stubborn_policy(None, []) == "stubborn"


class TestEmptyAgentSupport(unittest.TestCase):
    """Test that empty-string values are supported where appropriate."""

    def test_agent_with_empty_initial_works(self):
        """Agent with empty initial content should function normally."""
        agents = [
            Agent("a", "", echo_policy),
            Agent("b", "", echo_policy),
            Agent("c", "", echo_policy),
        ]
        result = Simulator(agents, max_rounds=5).run()
        assert result.reached is True
        assert result.consensus_value == ""

    def test_empty_initial_with_other_content(self):
        """Agent with empty initial can adopt non-empty content."""
        agents = [
            Agent("a", "red", echo_policy),
            Agent("b", "", echo_policy),
        ]
        result = Simulator(agents, max_rounds=5).run()
        assert result.reached is True
        assert result.consensus_value == "red"


if __name__ == "__main__":
    unittest.main()