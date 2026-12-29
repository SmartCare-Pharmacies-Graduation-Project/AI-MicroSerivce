"""Test helpers: a tiny, fully local BERT so embedding code runs for real, offline."""
from pathlib import Path

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

_WORDS = (
    "query passage headache medicine pain aspirin paracetamol cough syrup stomach "
    "gentle safe dose child adult allergy tablet cream how to bake a cake football "
    "weather the of for and with is what"
).split()


def build_tiny_encoder(tmp_path: Path, hidden: int = 32):
    """Return (tokenizer, model) — random weights, deterministic, ~20 KB."""
    torch.manual_seed(0)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ":"] + _WORDS
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab))
    tokenizer = BertTokenizerFast(str(vocab_file), do_lower_case=True)
    config = BertConfig(
        vocab_size=len(vocab), hidden_size=hidden, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=512,
    )
    return tokenizer, BertModel(config).eval()
