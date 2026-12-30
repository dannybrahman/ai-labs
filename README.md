# ai-labs

Exploratory ML/AI experiments: book projects, paper reproductions, and the extensions that grow out of them.

Polished, self-contained projects graduate to their own repos (linked below).

## Books

| Book | Folder | Status |
|------|--------|--------|
| *Build a Large Language Model (From Scratch)* — Sebastian Raschka | [`build-llm-from-scratch/`](build-llm-from-scratch/) | In progress |
| *Build an AI Agent (From Scratch)* — Jungjun Hur & Younghee Song | [`build-ai-agent-from-scratch/`](build-ai-agent-from-scratch/) | Finished |

## Experiments

| Project | Folder | What it explores |
|---------|--------|------------------|
| Agent spectrum | [`agent-spectrum/`](agent-spectrum/) | One agent task built four ways (LangChain, LangGraph, Deep Agents, OpenCode) to see where each approach's boundaries are. Graduated (see below); this folder is the working copy |

## Graduated projects

| Project | Repo | Grew out of |
|---------|------|-------------|
| Agent spectrum | [dannybrahman/agent-spectrum](https://github.com/dannybrahman/agent-spectrum) | `agent-spectrum/`, after *Build an AI Agent (From Scratch)* |

## Setup

Requires Python ≥ 3.10 (macOS system Python 3.9 is too old for current PyTorch), e.g. `brew install python@3.12`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt   # also installs the book folders as editable `llm` and `agent` packages
```
