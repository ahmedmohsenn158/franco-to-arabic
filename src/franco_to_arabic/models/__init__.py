"""Sequence-to-sequence models trained from scratch.

    M1  LSTMSeq2Seq          BiLSTM encoder + attention LSTM decoder
    M2  TransformerSeq2Seq   pre-LN Transformer encoder-decoder

`build_model(model_config, source_encoder, target_tokenizer)` picks the model and
the source representation (one-hot / trainable / char+word) from the config.
"""

from __future__ import annotations

from torch import nn

from ..features.char_word import CharWordFeaturizer
from .decoding import beam_decode, greedy_decode
from .embedding import SourceEmbedding
from .ensemble import EnsembleSeq2Seq
from .lstm import LSTMSeq2Seq
from .transformer import TransformerSeq2Seq

__all__ = [
    "EnsembleSeq2Seq",
    "LSTMSeq2Seq",
    "SourceEmbedding",
    "TransformerSeq2Seq",
    "beam_decode",
    "build_model",
    "count_parameters",
    "greedy_decode",
]


def _source_embedding(cfg: dict, source_encoder, dim: int, project_to=None):
    if isinstance(source_encoder, CharWordFeaturizer):
        return SourceEmbedding(
            "char_word",
            len(source_encoder.chars),
            dim,
            num_words=len(source_encoder.words),
            num_bies=source_encoder.num_bies,
            dropout=cfg.get("dropout", 0.1),
        )
    return SourceEmbedding(
        cfg.get("embedding", "trainable"),
        len(source_encoder),
        dim,
        project_to=project_to,
    )


def build_model(cfg: dict, source_encoder, target_tokenizer) -> nn.Module:
    kind = cfg["type"]
    tgt_vocab = len(target_tokenizer)
    if kind == "lstm":
        src = _source_embedding(cfg, source_encoder, cfg.get("src_emb_dim", 256))
        return LSTMSeq2Seq(
            src,
            tgt_vocab,
            tgt_emb_dim=cfg.get("tgt_emb_dim", 256),
            enc_hidden=cfg.get("enc_hidden", 512),
            enc_layers=cfg.get("enc_layers", 3),
            dec_hidden=cfg.get("dec_hidden", 1024),
            dropout=cfg.get("dropout", 0.25),
        )
    if kind == "transformer":
        dim = cfg.get("dim", 512)
        src = _source_embedding(cfg, source_encoder, dim, project_to=dim)
        return TransformerSeq2Seq(
            src,
            tgt_vocab,
            dim=dim,
            heads=cfg.get("heads", 8),
            ffn=cfg.get("ffn", 2048),
            enc_layers=cfg.get("enc_layers", 6),
            dec_layers=cfg.get("dec_layers", 6),
            dropout=cfg.get("dropout", 0.1),
            max_len=cfg.get("max_len", 2048),
            scale_source=cfg.get("scale_source", False),
        )
    raise ValueError(f"unknown model type {kind!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
