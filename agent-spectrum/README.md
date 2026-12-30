# agent-spectrum

A proof of concept for understanding where the boundaries are between the ways of building an agent.
The **same task** is solved with the **same model** and the **same business tools** at four points on the
spectrum. Only the starting point changes.

```
more control                                                       more done for you
──────────────────────────────────────────────────────────────────────────────────►
from scratch  →  parts library  →  agent framework  →  harness framework  →  finished harness
(the book)       p1: LangChain     p2: LangGraph       p3: Deep Agents        p4: OpenCode
                 we write the      we draw the loop;   loop given; we hand    we only configure
                 loop              runtime runs it     over our tools         (config + MCP server)
```

## The task

Audit 12 sales orders (`workspace/orders.csv`) against a discount policy (`workspace/discount_policy.md`).
Non-USD orders must be converted with the `get_exchange_rate` tool before applying the 10,000 USD
threshold, and the answer is returned through a `submit_answer` tool, so it arrives as structured
tool-call arguments with no text parsing. The answer key is computed in code (`spectrum/common.py`),
outside the folder the agents can read.

## Layout

| Path | What it is |
|---|---|
| `workspace/` | The only files the agents can see |
| `spectrum/common.py` | Task prompt, business tools, answer key, `Result` shape (shared by all points) |
| `spectrum/file_tools.py` | File tools p1/p2 must write themselves (p3/p4 have built-in ones) |
| `spectrum/p1_parts.py` | LangChain integrations + a hand-written ReAct loop |
| `spectrum/p2_framework.py` | The same loop as a LangGraph graph, with checkpoints and interrupts |
| `spectrum/p3_harness_fw.py` | `create_deep_agent` with our two tools and a read-only filesystem |
| `spectrum/p4_harness.py` + `mcp_server.py` | OpenCode config + an MCP server for our tools |
| `spectrum/compare.py` | Runs N trials per point; saves runs to `runs/` (git-ignored) |
| `spectrum/inspect_request.py` | Captures the exact first request p1–p3 send, without calling the model |
| `experiments.ipynb` | Six predict → run → takeaway experiments |
| `tests/` | Offline tests with a scripted fake model (no API calls) |

## Setup and running

```bash
source ../.venv/bin/activate          # repo venv; deps are in ../requirements.txt
npm install -g opencode-ai            # p4 only
# ANTHROPIC_API_KEY is read from ../build-ai-agent-from-scratch/.env

python -m pytest tests -q             # free, offline
python -m spectrum.p1_parts           # one run of one point (p1_parts, p2_framework, p3_harness_fw, p4_harness)
python -m spectrum.compare --trials 5 # all points, N runs each
```

Then work through `experiments.ipynb` from top to bottom. With `TRIALS = 5` the whole notebook costs
roughly $0.10–0.20 on Claude Haiku 5.5.

## Gotchas found while building

- `opencode run` waits forever when stdin isn't a terminal: run it with stdin closed (`< /dev/null`).
- OpenCode 1.x rejects the V2 config shape shown in its current docs (`permissions` list, `mcp.servers`).
  Use V1: a `permission` map and `mcp.<name>`.
- p4 runs in a temporary copy of the workspace outside the repo, so OpenCode doesn't pick up the repo's
  `CLAUDE.md` files as extra context.
