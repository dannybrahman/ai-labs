# Build an AI Agent (From Scratch)

Working through Jungjun Hur & Younghee Song's book (Manning) chapter by chapter.
Reference code: https://github.com/shangrilar/ai-agent-from-scratch

| Chapter | Topic | Status |
|---------|-------|--------|
| 1 | What is an AI agent? | ☐ |
| 2 | The brain: LLM API basics | ☐ |
| 3 | Enabling actions: tool use and function calling | ☐ |
| 4 | Implementing a basic ReAct agent | ☐ |
| 5 | Knowledge bases with RAG (and file tools) | ☐ |
| 6 | Adding memory | ☐ |
| 7 | Planning and reflection | ☐ |
| 8 | Code execution | ☐ |
| 9 | Multi-agent systems | ☐ |
| 10 | Evaluating agents | ☐ |

Chapter titles are approximate (from the companion repo); fix them to match your copy.

## Setup

Uses the repo-root venv (`pip install -r ../requirements.txt` installs this folder as the editable `agent` package).
API keys: `cp .env.example .env` and fill in only what the current chapter needs. Start with `OPENAI_API_KEY`.

## Evaluating the agent (GAIA)

`main.py` is the command-line entry point. Use it to measure every change to `agent/` on the same benchmark:

```bash
python main.py eval                         # agent + calculator + web search, 20 Level 1 problems
python main.py eval --tools none            # bare-LLM baseline (what Ch 2 measured)
python main.py eval --repeats 3 --label "shorter tool results"   # repeats show the noise
python main.py eval --help                  # all options (models, level, limit, skip-files, max-steps)
python main.py eval --tools mcp           # tools from Tavily's hosted MCP server (mcp-local = the book's npx server)
python main.py eval --files --compress    # + file tools and attachments, + search-result compression (Ch 5)
python main.py eval --optimize-context 20000   # compact, then summarize, requests above 20k tokens (Ch 6)
```

Each run prints accuracy, steps, cost and time, and saves `runs/gaia/<timestamp>_<label>.json` with the config, the git commit
(and whether `agent/` had uncommitted changes), every per-problem result and the summary. `runs/` is git-ignored.

## Layout

- `main.py`: CLI (`eval` = GAIA benchmark).
- `agent/`: reusable package, filled in chapter by chapter.
- `tests/`: invariant tests for `agent/` using a fake LLM, with no API calls (`pytest tests`).
Chapter folders (`chXX-*/`) mostly hold the book's own code, so they're kept local and aren't in this repo.

- `chXX-*/notebook.ipynb`: the book's code. Run it and predict the outputs; don't hand-type it.
- `chXX-*/experiments.ipynb`: "what if" experiments: predict, then run, then write a takeaway.
- `chXX-*/from_memory.md`: end-of-chapter concept recall, book closed (graded by Claude).
- `ch03`, `ch04`, `ch10/from_memory.py`: hand-written core only: tool dispatch, the ReAct loop, the eval loop.
