import pytest
import torch

from franco_to_arabic.features import CharTokenizer, CharWordFeaturizer, WordTokenizer
from franco_to_arabic.features.data import Seq2SeqDataset, collate
from franco_to_arabic.models import build_model, greedy_decode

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
