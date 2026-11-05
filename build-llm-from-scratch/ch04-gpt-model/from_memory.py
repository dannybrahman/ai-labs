"""Hand-written core, book closed (also write from_memory.md for the concepts).

Goal: TransformerBlock.forward only: pre-norm -> attention -> shortcut, then pre-norm -> feed-forward -> shortcut.
Import MultiHeadAttention etc. from `llm` and focus on the wiring and shapes.

After finishing, diff against the book's version and log gaps in ../NOTES.md.
"""


if __name__ == "__main__":
    # TODO: implement, then sanity check: input [2, 4, 768] -> output [2, 4, 768]
    pass
