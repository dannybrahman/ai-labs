"""Hand-written core, book closed (also write from_memory.md for the concepts).

Goal: the training loop: forward -> cross-entropy on flattened logits/targets -> backward -> step -> zero_grad,
plus periodic eval loss. Import the model and dataloader from `llm`.

After finishing, diff against the book's version and log gaps in ../NOTES.md.
"""


if __name__ == "__main__":
    # TODO: implement, then sanity check: loss goes down when overfitting a tiny dataset
    pass
