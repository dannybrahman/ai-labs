"""Ch 2: Working with text data.

Pipeline: raw text -> token IDs -> sliding-window (input, target) pairs -> batches
-> token + positional embeddings (the actual input to the transformer).
"""

from __future__ import annotations

import re

import tiktoken
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

UNK = "<|unk|>"
EOT = "<|endoftext|>"

# Split on punctuation, double-dash, and whitespace, keeping the delimiters (capture group).
_SPLIT_RE = re.compile(r'([,.:;?_!"()\']|--|\s)')
# On decode, remove the space that " ".join() puts before punctuation.
_DETOK_RE = re.compile(r'\s+([,.:;?!"()\'])')


def simple_split(text: str) -> list[str]:
    """Word-level pre-tokenization: words and punctuation become separate tokens; whitespace is dropped."""
    return [t.strip() for t in _SPLIT_RE.split(text) if t.strip()]


def build_vocab(text: str, special_tokens: tuple[str, ...] = (EOT, UNK)) -> dict[str, int]:
    """Map every unique token in `text` (sorted) to an ID; special tokens get the last IDs."""
    tokens = sorted(set(simple_split(text)))
    tokens.extend(t for t in special_tokens if t not in tokens)
    return {tok: i for i, tok in enumerate(tokens)}


class SimpleTokenizer:
    """Word-level tokenizer (book's SimpleTokenizerV2).

    Out-of-vocabulary words map to <|unk|>, so information is lost. That limitation is
    the reason BPE exists.
    """

    def __init__(self, vocab: dict[str, int]):
        # Copy rather than mutate the caller's dict.
        self.str_to_int = dict(vocab)
        self.int_to_str = {i: s for s, i in self.str_to_int.items()}
        self.has_unk = UNK in self.str_to_int

    def encode(self, text: str) -> list[int]:
        tokens = simple_split(text)
        if self.has_unk:
            tokens = [t if t in self.str_to_int else UNK for t in tokens]
        return [self.str_to_int[t] for t in tokens]  # KeyError on OOV if no <|unk|>

    def decode(self, ids: list[int]) -> str:
        text = " ".join(self.int_to_str[i] for i in ids)
        return _DETOK_RE.sub(r"\1", text)


def get_bpe_tokenizer(name: str = "gpt2") -> tiktoken.Encoding:
    """GPT-2's byte-level BPE (50,257 tokens). It never needs <|unk|> because any string
    can fall back to single-byte tokens."""
    return tiktoken.get_encoding(name)


class GPTDataset(Dataset):
    """Sliding-window next-token-prediction dataset (book's GPTDatasetV1).

    Each sample is a pair (input, target) of length `max_length`, where target is input
    shifted one token to the right. So one sample holds `max_length` prediction tasks:
    predict target[i] given input[:i+1].

    `stride` sets how far the window moves between samples. stride < max_length means
    samples overlap; stride > max_length means some tokens are never used.
    """

    def __init__(self, txt: str, tokenizer, max_length: int, stride: int):
        if max_length < 1 or stride < 1:
            raise ValueError("max_length and stride must be >= 1")
        token_ids = tokenizer.encode(txt, allowed_special={EOT})
        self.input_ids: list[torch.Tensor] = []
        self.target_ids: list[torch.Tensor] = []
        # Last valid start i needs i + max_length < len(token_ids) so the target fits.
        for i in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i : i + max_length]))
            self.target_ids.append(torch.tensor(token_ids[i + 1 : i + max_length + 1]))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader(
    txt: str,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
    tokenizer=None,
) -> DataLoader:
    """Batches of (inputs, targets), each shaped [batch_size, max_length].

    drop_last=True avoids a smaller final batch, which can cause loss spikes during training.
    """
    tokenizer = tokenizer or get_bpe_tokenizer()
    dataset = GPTDataset(txt, tokenizer, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )


class GPTEmbedding(nn.Module):
    """Token embedding + learned absolute positional embedding (used by the GPT model in ch4).

    The token embedding is a lookup table (equivalent to one-hot @ W). Without the
    positional term, the transformer would see a sequence as an unordered set of tokens,
    because attention is permutation-equivariant.
    """

    def __init__(self, vocab_size: int, context_length: int, emb_dim: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, emb_dim)
        self.pos_emb = nn.Embedding(context_length, emb_dim)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        # idx: [batch, seq_len] token IDs -> [batch, seq_len, emb_dim]
        seq_len = idx.shape[1]
        if seq_len > self.pos_emb.num_embeddings:
            raise ValueError(f"seq_len {seq_len} exceeds context_length {self.pos_emb.num_embeddings}")
        positions = torch.arange(seq_len, device=idx.device)
        return self.tok_emb(idx) + self.pos_emb(positions)  # [seq_len, emb_dim] broadcasts over batch
