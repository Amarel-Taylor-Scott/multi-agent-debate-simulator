# Multi-agent Consensus Simulator (MACS)

A small, self-contained, dependency-free simulator of **N agents** with
**deterministic role policies** passing messages in rounds until they reach
**consensus**, get stuck in a **loop**, or exhaust **`max_rounds`**.

- Pure Python standard library — no third-party dependencies.
- Deterministic, reproducible runs (given the same agents and inputs).
- Tracks full message history and detects repeating states (loops).
- Ships with a few built-in policies: `echo`, `leader`, `compromise`,
  `stubborn`.

## Install

No install required. Clone the repo and use it directly:

```bash
git clone <your-repo-url> macs
cd macs
python3 -m macs --help
```

(There is nothing to `pip install`; just make sure the `macs/` package is on
your path, e.g. by running commands from the repository root.)

## Quick start (library)

```python
from macs import Agent, Simulator, echo_policy, stubborn_policy

agents = [
    Agent("a", "red", echo_policy),
    Agent("b", "red", echo_policy),
    Agent("c", "blue", echo_policy),
]

result = Simulator(agents, max_rounds=20).run()
print(result.reached, result.reason, result.consensus_value)
# True consensus red
```

## Quick start (CLI)

Agents are specified as `NAME:INITIAL:POLICY`:

```bash
# A group that converges via echo (majority) policy.
python3 -m macs --agent a:red:echo --agent b:red:echo --agent c:blue:echo --verbose

# A stubborn agent that never moves -> hits max_rounds.
python3 -m macs --agent a:red:stubborn --agent b:blue:stubborn --max-rounds 5

# Two stubborn agents with a leader that never changes -> a loop.
python3 -m macs --agent a:red:stubborn --agent b:blue:stubborn --agent c:leader:leader --max-rounds 10 --verbose
```

The CLI exits `0` when consensus is reached and `1` otherwise.

## How it works

Each **round**:

1. Every agent observes the contents broadcast by all agents in the *previous*
   round (nothing on round 0).
2. Each agent applies its **policy** — a pure, deterministic function
   `(own_last_content, seen_contents) -> new_content` — to choose what to say.
3. The simulator records every `Message` in `result.history`.

After each round the simulator checks, in order:

- **Consensus**: all agents stated the same content this round → stop.
- **Loop**: the full round state (the tuple of all agents' contents in agent
  order) repeats a state seen in an earlier round → stop with `reason="loop"`.
- Otherwise continue until **`max_rounds`** is exhausted.

### Built-in policies

| Policy       | Behavior                                                        |
|--------------|-----------------------------------------------------------------|
| `echo`       | Adopt the most common content seen last round (deterministic tie-break by first occurrence). |
| `leader`     | Never changes its mind once it has spoken.                      |
| `compromise` | Moves to a majority only if a clear majority (>half) exists; otherwise holds. |
| `stubborn`   | Always restates its initial opinion; never moves.               |

You can supply your own policy — any callable
`(own: Optional[str], seen: List[str]) -> str` — to `Agent(name, initial, policy)`.

## Result fields

`Simulator.run()` returns a `ConsensusResult`:

| Field              | Description                                              |
|-------------------|----------------------------------------------------------|
| `reached`         | `True` if all agents agreed on one content.              |
| `reason`          | `"consensus"`, `"loop"`, or `"max_rounds"`.              |
| `rounds`          | Number of rounds actually executed.                      |
| `final_contents`  | `{agent_name: final_content}` mapping.                   |
| `history`         | List of every `Message(round_index, sender, content)`.   |
| `loop_round`      | Round index of the earlier repeated state, if a loop.    |
| `consensus_value` | The agreed content, if reached; else `None`.             |

## Testing

Tests use only `unittest` and plain `assert`, so they collect and pass under
both runners:

```bash
python3 -m unittest discover -v
python3 -m pytest -q
```

A syntax check across the whole package:

```bash
python3 -m py_compile macs/*.py test_*.py
```

## License

MIT — see `LICENSE`.