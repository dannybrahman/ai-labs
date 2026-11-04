"""Ch 6–7 — Fine-tuning (+ Appendix E LoRA).

TODO (ch 6, classification):
- [ ] Spam dataset prep: balance, split, pad to max length
- [ ] Replace output head with classification head; freeze/unfreeze layers
- [ ] Classification loss/accuracy on last-token logits

TODO (ch 7, instruction following):
- [ ] Alpaca-style prompt formatting
- [ ] Custom collate: pad, shift targets, mask padding with -100
- [ ] Instruction fine-tuning loop + response extraction
- [ ] LLM-as-judge scoring of responses   <-- extension hook: judge reliability

TODO (App. E, LoRA):
- [ ] LoRALayer + LinearWithLoRA; swap into model
"""
