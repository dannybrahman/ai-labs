"""Invariant tests for llm.data (ch2)."""

from pathlib import Path

import pytest
import torch

from llm.data import (
    EOT,
    UNK,
    GPTDataset,
    GPTEmbedding,
    SimpleTokenizer,
    build_vocab,
    create_dataloader,
    get_bpe_tokenizer,
)

VERDICT = (Path(__file__).parents[1] / "ch02-text-data" / "the-verdict.txt").read_text(encoding="utf-8")


# --- Simple tokenizer -------------------------------------------------------

def test_vocab_specials_get_last_ids():
    vocab = build_vocab(VERDICT)
    n = len(vocab)
    assert vocab[EOT] == n - 2 and vocab[UNK] == n - 1
    assert len(set(vocab.values())) == n  # IDs are unique


def test_simple_roundtrip_in_vocab():
    tok = SimpleTokenizer(build_vocab(VERDICT))
    text = '"It\'s the last he painted, you know," Mrs. Gisburn said with pardonable pride.'
    ids = tok.encode(text)
    # Token-level round trip is exact...
    assert tok.encode(tok.decode(ids)) == ids
    # ...but whitespace is lost: word-level decode can't know `It's` had no spaces.
    assert tok.decode(ids) != text


def test_simple_unknown_words_become_unk():
    vocab = build_vocab(VERDICT)
    tok = SimpleTokenizer(vocab)
    ids = tok.encode("Hello, do you like tea?")
    assert vocab[UNK] in ids
    assert "Hello" not in tok.decode(ids)  # information is lost


def test_simple_tokenizer_does_not_mutate_vocab():
    vocab = {"a": 0, UNK: 1}
    before = dict(vocab)
    SimpleTokenizer(vocab)
    SimpleTokenizer(vocab)
    assert vocab == before


# --- BPE ---------------------------------------------------------------------

def test_bpe_roundtrip_any_string():
    tok = get_bpe_tokenizer()
    for text in ["Akwirw ier", "someunknownPlace", "数字 12345 🙂", f"a {EOT} b"]:
        assert tok.decode(tok.encode(text, allowed_special={EOT})) == text


def test_bpe_eot_is_single_special_token():
    tok = get_bpe_tokenizer()
    assert tok.encode(EOT, allowed_special={EOT}) == [50256]


# --- Sliding window dataset ---------------------------------------------------

@pytest.mark.parametrize("max_length,stride", [(4, 1), (4, 4), (8, 3), (16, 32)])
def test_dataset_shift_and_count(max_length, stride):
    tok = get_bpe_tokenizer()
    n_tokens = len(tok.encode(VERDICT))
    ds = GPTDataset(VERDICT, tok, max_length, stride)
    assert len(ds) == len(range(0, n_tokens - max_length, stride))
    for idx in (0, len(ds) - 1):
        x, y = ds[idx]
        assert x.shape == y.shape == (max_length,)
        assert torch.equal(x[1:], y[:-1])  # target is input shifted by one


def test_dataset_consecutive_windows_offset_by_stride():
    tok = get_bpe_tokenizer()
    ids = tok.encode(VERDICT)
    ds = GPTDataset(VERDICT, tok, max_length=5, stride=3)
    assert ds[2][0].tolist() == ids[6:11]


def test_dataloader_batch_shapes():
    dl = create_dataloader(VERDICT, batch_size=8, max_length=4, stride=4, shuffle=False)
    x, y = next(iter(dl))
    assert x.shape == y.shape == (8, 4)
    assert x.dtype == torch.long
    assert all(b[0].shape[0] == 8 for b in dl)  # drop_last: every batch is full


# --- Embeddings --------------------------------------------------------------

def test_embedding_shape_and_position_effect():
    torch.manual_seed(0)
    emb = GPTEmbedding(vocab_size=50257, context_length=4, emb_dim=16)
    idx = torch.tensor([[7, 7, 7, 7]])
    out = emb(idx)
    assert out.shape == (1, 4, 16)
    # Same token at different positions -> different vectors (positional info added).
    assert not torch.allclose(out[0, 0], out[0, 1])


def test_embedding_rejects_too_long_sequence():
    emb = GPTEmbedding(vocab_size=10, context_length=4, emb_dim=2)
    with pytest.raises(ValueError):
        emb(torch.zeros(1, 5, dtype=torch.long))
