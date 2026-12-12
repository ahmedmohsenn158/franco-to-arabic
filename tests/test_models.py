import pytest
import torch

from franco_to_arabic.features import CharTokenizer, CharWordFeaturizer, WordTokenizer
from franco_to_arabic.features.data import Seq2SeqDataset, collate
from franco_to_arabic.models import (
    EnsembleSeq2Seq,
    beam_decode,
    build_model,
    greedy_decode,
)
from franco_to_arabic.training.loss import sequence_loss

FRANCO = ["ana 3ayez aroo7", "keda kowayes", "3shan 7aga", "el sa3a 5"]
EGYPTIAN = ["أنا عايز أروح", "كده كويس", "عشان حاجة", "الساعة ٥"]

SMALL = {
    "lstm": {
        "type": "lstm",
        "src_emb_dim": 32,
        "tgt_emb_dim": 32,
        "enc_hidden": 32,
        "enc_layers": 2,
        "dec_hidden": 64,
        "dropout": 0.0,
    },
    "transformer": {
        "type": "transformer",
        "dim": 32,
        "heads": 4,
        "ffn": 64,
        "enc_layers": 2,
        "dec_layers": 2,
        "dropout": 0.0,
        "max_len": 256,
    },
}


def _setup(model_type, representation="char", embedding="trainable"):
    torch.manual_seed(0)
    chars_src, chars_tgt = CharTokenizer.fit(FRANCO), CharTokenizer.fit(EGYPTIAN)
    if representation == "char_word":
        source = CharWordFeaturizer(chars_src, WordTokenizer.fit(FRANCO))
    else:
        source = chars_src
    cfg = dict(SMALL[model_type], embedding=embedding)
    model = build_model(cfg, source, chars_tgt)
    ds = Seq2SeqDataset(FRANCO, EGYPTIAN, source, chars_tgt)
    batch = collate([ds[i] for i in range(len(ds))])
    return model, batch, chars_tgt


@pytest.mark.parametrize("model_type", ["lstm", "transformer"])
@pytest.mark.parametrize(
    "representation,embedding",
    [("char", "trainable"), ("char", "onehot"), ("char_word", "trainable")],
)
def test_step_decoding_matches_teacher_forcing(model_type, representation, embedding):
    model, batch, _ = _setup(model_type, representation, embedding)
    model.eval()
    with torch.no_grad():
        full = model(batch)  # (B, T, V)
        state = model.init_state(model.encode(batch))
        tgt = batch["tgt"]
        for t in range(tgt.size(1) - 1):
            step, state = model.decode_step(tgt[:, t], state)
            assert torch.allclose(step, full[:, t], atol=1e-4), t


def test_reorder_state_keeps_rows_consistent():
    for model_type in ("lstm", "transformer"):
        model, batch, _ = _setup(model_type)
        model.eval()
        with torch.no_grad():
            full = model(batch)
            state = model.init_state(model.encode(batch))
            tgt = batch["tgt"]
            _, state = model.decode_step(tgt[:, 0], state)
            keep = torch.tensor([3, 1])
            state = model.reorder_state(state, keep)
            step, _ = model.decode_step(tgt[keep, 1], state)
            assert torch.allclose(step, full[keep, 1], atol=1e-4)


@pytest.mark.parametrize("model_type", ["lstm", "transformer"])
def test_models_overfit_a_tiny_set(model_type):
    model, batch, tgt_tok = _setup(model_type)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(300):
        logits = model(batch)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            batch["tgt"][:, 1:].reshape(-1),
            ignore_index=0,
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    decoded = [tgt_tok.decode(ids) for ids in greedy_decode(model, batch)]
    assert decoded == EGYPTIAN
    beamed = [tgt_tok.decode(ids) for ids in beam_decode(model, batch, beam=4)]
    assert beamed == EGYPTIAN


@pytest.mark.parametrize("model_type", ["lstm", "transformer"])
def test_beam_of_one_is_greedy(model_type):
    model, batch, _ = _setup(model_type)
    model.eval()
    assert beam_decode(model, batch, beam=1) == greedy_decode(model, batch)


@pytest.mark.parametrize("model_type", ["lstm", "transformer"])
@pytest.mark.parametrize("max_scores", [10**9, 200, 1])  # direct, chunks, one by one
def test_sequence_loss_matches_plain_cross_entropy(model_type, max_scores):
    model, batch, _ = _setup(model_type)
    model.train()  # dropout is 0 in SMALL
    logits = model(batch)
    plain = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        batch["tgt"][:, 1:].reshape(-1),
        ignore_index=0,
        label_smoothing=0.1,
    )
    plain.backward()
    expected = {n: p.grad.clone() for n, p in model.named_parameters()}
    model.zero_grad()
    loss = sequence_loss(model, batch, label_smoothing=0.1, max_scores=max_scores)
    loss.backward()
    assert torch.allclose(loss, plain, atol=1e-6)
    for name, param in model.named_parameters():
        assert torch.allclose(param.grad, expected[name], atol=1e-6), name


@pytest.mark.parametrize(
    "representation,embedding",
    [("char", "trainable"), ("char", "onehot"), ("char_word", "trainable")],
)
def test_scaled_source_is_as_large_as_the_positions(representation, embedding):
    torch.manual_seed(0)
    chars_src, chars_tgt = CharTokenizer.fit(FRANCO), CharTokenizer.fit(EGYPTIAN)
    source = chars_src
    if representation == "char_word":
        source = CharWordFeaturizer(chars_src, WordTokenizer.fit(FRANCO))
    cfg = dict(SMALL["transformer"], embedding=embedding, dim=256, scale_source=True)
    model = build_model(cfg, source, chars_tgt).eval()
    batch = collate([Seq2SeqDataset(FRANCO, None, source)[0]])
    with torch.no_grad():
        rms = (model.src_embed(batch) * model.src_scale).pow(2).mean().sqrt()
    assert 0.3 < float(rms) < 3.0


def test_source_scaling_is_off_unless_configured():
    model, _, _ = _setup("transformer")  # older checkpoints have no scale_source
    assert model.src_scale == 1.0


class _MarkovModel(torch.nn.Module):
    """Next-token log-probabilities depend only on the previous token."""

    def __init__(self, table: dict[int, dict[int, float]], vocab: int = 8) -> None:
        super().__init__()
        logits = torch.full((vocab, vocab), -30.0)
        for prev, nxt in table.items():
            for token, prob in nxt.items():
                logits[prev, token] = float(torch.tensor(prob).log())
        self.logits = logits

    def encode(self, batch):
        return {"rows": torch.arange(batch["src"].size(0))}

    def init_state(self, enc):
        return {"rows": enc["rows"]}

    def decode_step(self, prev, state):
        return self.logits[prev], state

    @staticmethod
    def reorder_state(state, index):
        return {"rows": state["rows"].index_select(0, index)}


def test_beam_finds_the_path_greedy_misses():
    # <s> -> 4 (0.5) or 5 (0.4); after 4 nothing is likely; after 5, </s> is certain.
    eos = 2
    table = {
        1: {4: 0.5, 5: 0.4, 6: 0.1},
        4: {6: 0.2, 7: 0.2, eos: 0.2, 4: 0.2, 5: 0.2},
        5: {eos: 0.99, 6: 0.01},
        6: {eos: 1.0},
        7: {eos: 1.0},
    }
    model = _MarkovModel(table)
    batch = {
        "src": torch.ones(3, 4, dtype=torch.long),
        "src_lengths": torch.tensor([4, 4, 4]),
    }
    assert greedy_decode(model, batch)[0][0] == 4
    assert beam_decode(model, batch, beam=2, length_penalty=0.0) == [[5]] * 3


def _trio():
    """LSTM and Transformer on characters, and an LSTM on characters + words."""
    lstm, _, tgt = _setup("lstm")
    transformer, _, _ = _setup("transformer")
    hybrid, batch, _ = _setup("lstm", "char_word")
    return [m.eval() for m in (lstm, transformer, hybrid)], batch, tgt


def test_ensemble_averages_the_probabilities():
    models, batch, _ = _trio()
    weights = [0.5, 0.3, 0.2]
    ensemble = EnsembleSeq2Seq(models, [5, 3, 2])  # normalized to sum to 1
    tgt = batch["tgt"]
    with torch.no_grad():
        expected = sum(w * m(batch).softmax(-1) for w, m in zip(weights, models))
        state = ensemble.init_state(ensemble.encode(batch))
        for t in range(tgt.size(1) - 1):
            if t == 2:  # rows must stay aligned in every member
                keep = torch.tensor([3, 1])
                state = ensemble.reorder_state(state, keep)
                tgt, expected = tgt[keep], expected[keep]
            scores, state = ensemble.decode_step(tgt[:, t], state)
            assert torch.allclose(scores.exp(), expected[:, t], atol=1e-5), t


def test_ensemble_of_copies_decodes_like_the_single_model():
    models, batch, _ = _trio()
    for model in models:
        copies = EnsembleSeq2Seq([model, model])
        assert greedy_decode(copies, batch) == greedy_decode(model, batch)
        assert beam_decode(copies, batch, beam=3) == beam_decode(model, batch, beam=3)


@pytest.mark.parametrize("weights", [[1.0], [1.0, 0.0], [1.0, -1.0]])
def test_ensemble_rejects_bad_weights(weights):
    models, _, _ = _trio()
    with pytest.raises(ValueError):
        EnsembleSeq2Seq(models[:2], weights)
