# Ch 2 — Working with text data: from memory

> Book closed, no notebooks, no AI. Bullet points and rough ASCII diagrams are fine.
> Aim for about 20 minutes. Leave blanks where you're unsure; they show what to study next.
> When done, ask Claude: "grade my from_memory.md".

## 1. The big picture
What problem does this chapter solve, and where does it sit in the full LLM pipeline?

## 2. Data flow with shapes
Trace raw text all the way to the tensor that enters the first transformer block.
Write the shape or type at every arrow. Use batch_size=8, max_length=4, emb_dim=256.

```
raw text (str) ──> ... ──> ? [?, ?, ?]
```

## 3. Why each design choice?
- Why BPE instead of word-level tokens? Why not character-level?
- Why is the target the input shifted by one?
- Why a sliding window, and what does `stride` trade off?
- Why `<|endoftext|>`? Why does GPT-2 not need `<|unk|>`?
- Why learned positional embeddings, and why are they *added* rather than concatenated?

## 4. What breaks if...
- ...the tokenizer had no `<|unk|>` and no byte fallback?
- ...stride > max_length?
- ...there were no positional embeddings?

## 5. Still fuzzy
Things you couldn't explain confidently.
