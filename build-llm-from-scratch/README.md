# Build a Large Language Model (From Scratch)

Working through Sebastian Raschka's book chapter by chapter. Reference code: https://github.com/rasbt/LLMs-from-scratch

| Chapter | Topic | Status |
|---------|-------|--------|
| 2 | Working with text data (tokenization, BPE, data loaders) | ☐ |
| 3 | Coding attention mechanisms | ☐ |
| 4 | Implementing a GPT model | ☐ |
| 5 | Pretraining on unlabeled data | ☐ |
| 6 | Fine-tuning for classification | ☐ |
| 7 | Fine-tuning to follow instructions | ☐ |
| A | Introduction to PyTorch | ☐ |
| D | Training loop extras (warmup, cosine decay, grad clipping) | ☐ |
| E | Parameter-efficient fine-tuning with LoRA | ☐ |

See [NOTES.md](NOTES.md) for questions and extension ideas.

## Layout

Workflow details: [CLAUDE.md](CLAUDE.md).

- `llm/` — reusable package, filled in chapter by chapter (`pip install -e .` via the repo's `requirements.txt`).
- `tests/` — invariant tests for `llm/` (`pytest tests`).
- `chXX-*/notebook.ipynb` — the book's code. Run it and predict the outputs; don't hand-type it.
- `chXX-*/experiments.ipynb` — "what if" experiments: predict, then run, then write a takeaway.
- `chXX-*/from_memory.md` — end-of-chapter concept recall, book closed (graded by Claude).
- `ch03`–`ch05/from_memory.py` — hand-written core only: attention, transformer block, training loop.
