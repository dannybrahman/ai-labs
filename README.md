# ai-labs

Exploratory ML/AI experiments: book projects, paper reproductions, and the extensions that grow out of them.

Polished, self-contained projects graduate to their own repos (linked below).

## Books

| Book | Folder | Status |
|------|--------|--------|
| *Build a Large Language Model (From Scratch)* — Sebastian Raschka | [`build-llm-from-scratch/`](build-llm-from-scratch/) | In progress |

## Graduated projects

_None yet._

## Setup

Requires Python ≥ 3.10 (macOS system Python 3.9 is too old for current PyTorch), e.g. `brew install python@3.12`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt   # also installs ./build-llm-from-scratch as the editable `llm` package
```
