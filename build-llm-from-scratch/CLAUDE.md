# Book project: Build a Large Language Model (From Scratch)

Mode: **book, chapter by chapter**. Follows the general learning rules in `../CLAUDE.md`.
Reference code: https://github.com/rasbt/LLMs-from-scratch

## Chapter folder (`chXX-*/`)

| File | Written by | Purpose |
|------|------------|---------|
| `notebook.ipynb` | Book code (pasted or generated, never hand-typed) | Run the chapter's code and predict key outputs before running each cell |
| `experiments.ipynb` | Claude | "What if" experiments: predict, then run, then write a takeaway |
| `from_memory.md` | Learner, book closed | Data flow with shapes, reasons for design choices, failure modes (template: `../templates/book-chapter/from_memory.md`) |
| `from_memory.py` | Learner, by hand | **Only ch03, ch04, ch05**: the 20–40 line core (causal attention, transformer block forward, training loop) |

## Per-chapter loop

1. Read the chapter, focusing on concepts. Write 3–5 questions in `NOTES.md`.
2. Run `notebook.ipynb`, predicting outputs first.
3. Claude implements the chapter's module in `llm/` with tests in `tests/` and writes
   `experiments.ipynb`, which imports the module. The learner works through the experiments.
4. Write `from_memory.md` with the book closed. Then ask Claude to grade it.
5. The learner reviews the `llm/` code and must be able to explain every line.
6. Log surprises and gaps in `NOTES.md` and tick the chapter in `README.md`.

## Claude specifics

- **Grading `from_memory.md`:** compare against the chapter. Mark each section as solid,
  partly right, or missing, then ask 3–5 targeted questions on the weakest areas. Don't rewrite
  their answers. Append the gaps to `NOTES.md` under the chapter.
- **`llm/` package:** keep the book's structure and names so the code maps back to the text.
  Later chapters import from earlier modules. Run `pytest tests` before declaring done.
- For ch03–ch05, don't write the core piece in `from_memory.py`; give hints instead.
