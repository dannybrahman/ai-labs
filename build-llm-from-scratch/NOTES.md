# Notes & extension ideas

Log questions, surprises, and "what if" ideas as you go. The best ones become standalone projects.

## Candidate extensions

- [ ] **Judge reliability / eval harness** (ch7): multi-judge agreement vs. human labels, position & verbosity bias, contamination checks, bootstrap CIs.
- [ ] **Pretraining data ablations** (ch5): fixed token budget; raw vs. MinHash-dedup vs. quality-filtered vs. domain mix → val loss + downstream scores.
- [ ] **Post-training comparison** (ch6–7, app. E): SFT vs. SFT+DPO vs. LoRA vs. full FT — quality, memory, wall-clock; scale 124M → 355M/774M.
- [ ] **Systems** (optional): KV cache, SDPA/FlashAttention, mixed precision, DDP — tokens/sec benchmarks.

## Chapter notes

### Ch 2 — Text data

- Bug found in my original hand-pasted `SimpleTokenizerV2` (notebook since rewritten): it mutates the caller's `vocab` and assigns `<|unk|>` twice, leaving holes in the IDs. Creating it twice makes the first tokenizer unable to decode. See `experiments.ipynb` E2; fixed in `llm/data.py`.
- Word-level decode is lossy for whitespace (`"It's` becomes `" It' s`). BPE round-trips exactly.

### Ch 3 — Attention

### Ch 4 — GPT model

### Ch 5 — Pretraining

### Ch 6 — Classification fine-tuning

### Ch 7 — Instruction fine-tuning
