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

- `llm/` — reusable package, filled in chapter by chapter (`pip install -e .` via the repo's `requirements.txt`).
- `chXX-*/notebook.ipynb` — type-along exploration while reading.
- `chXX-*/from_memory.py` — end-of-chapter rebuild of the core idea, book closed.
