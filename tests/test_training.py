import json

import polars as pl
import pytest
import torch

from franco_to_arabic.features import CharTokenizer, WordTokenizer
from franco_to_arabic.training.config import load_config
from franco_to_arabic.training.evaluation import evaluate_checkpoint, predict_file
from franco_to_arabic.training.trainer import Trainer, limit_gpu_memory

FRANCO = ["ana 3ayez aroo7", "keda kowayes", "3shan 7aga", "el sa3a 5"]
EGYPTIAN = ["أنا عايز أروح", "كده كويس", "عشان حاجة", "الساعة ٥"]


@pytest.fixture
def workspace(tmp_path):
    seg = pl.DataFrame({"Franco": FRANCO * 8, "Egyptian": EGYPTIAN * 8}).with_columns(
        pl.col("Franco").str.len_chars().cast(pl.Int32).alias("src_len"),
        pl.col("Egyptian").str.len_chars().cast(pl.Int32).alias("tgt_len"),
    )
    seg.write_parquet(tmp_path / "train.parquet")
    docs = pl.DataFrame(
        {
            "ID": [1, 2],
            "Franco_clean": ["ana 3ayez aroo7\n\nkeda kowayes", "3shan 7aga"],
            "Egyptian_clean": ["أنا عايز أروح\n\nكده كويس", "عشان حاجة"],
        }
    )
    docs.write_parquet(tmp_path / "dev.parquet")
    (tmp_path / "gap.json").write_text(json.dumps({"gap_map": {"0": 0, "1": 1}}))
    feats = tmp_path / "features"
    CharTokenizer.fit(FRANCO).save(feats / "char" / "src")
    CharTokenizer.fit(EGYPTIAN).save(feats / "char" / "tgt")
    WordTokenizer.fit(FRANCO).save(feats / "word" / "src")
    config = tmp_path / "config.yaml"
    config.write_text(
        f"""
name: tiny
representation: char
data:
  train: {tmp_path / "train.parquet"}
  dev: {tmp_path / "dev.parquet"}
  gap_map: {tmp_path / "gap.json"}
  features: {feats}
output:
  checkpoints: {tmp_path / "ckpt"}
  runs: {tmp_path / "runs"}
model:
  type: transformer
  dim: 32
  heads: 4
  ffn: 64
  enc_layers: 1
  dec_layers: 1
  dropout: 0.0
  max_len: 256
train:
  device: cpu
  epochs: 40
  max_chars_per_batch: 200
  lr: 3.0e-3
  warmup_steps: 10
  num_workers: 0
  eval_every: 100
  eval_docs: 2
  save_every: 20
  log_every: 10
  label_smoothing: 0.0
""",
        encoding="utf-8",
    )
    return tmp_path, config


def test_config_inherit_and_overrides(tmp_path):
    (tmp_path / "base.yaml").write_text("train:\n  lr: 1.0\n  epochs: 1\nname: base\n")
    (tmp_path / "child.yaml").write_text(
        "inherit: base.yaml\nname: child\ntrain:\n  lr: 2.0\n"
    )
    cfg = load_config(tmp_path / "child.yaml", ["train.epochs=3", "model.type=lstm"])
    assert cfg == {
        "name": "child",
        "train": {"lr": 2.0, "epochs": 3},
        "model": {"type": "lstm"},
    }


def test_train_resume_evaluate_and_predict(workspace):
    tmp, config_path = workspace
    config = load_config(config_path, ["train.max_steps=60"])
    trainer = Trainer(config)
    first_steps = trainer.steps_per_epoch
    assert first_steps > 1
    trainer.train()
    assert (tmp / "ckpt" / "tiny" / "last.pt").exists()
    assert (tmp / "ckpt" / "tiny" / "best.pt").exists()

    # a second run with a larger budget resumes from step 60, not from 0
    config = load_config(config_path, ["train.max_steps=400"])
    resumed = Trainer(config)
    assert resumed.step == 60
    resumed.train()
    assert resumed.step == 400

    metrics = evaluate_checkpoint(
        tmp / "ckpt" / "tiny" / "best.pt", tmp / "dev.parquet", tmp / "out"
    )
    assert metrics["documents"] == 2
    assert metrics["cer"] < 0.05  # the tiny set is memorized, blank line restored
    assert (tmp / "out" / "dev_metrics.json").exists()

    beamed = evaluate_checkpoint(
        tmp / "ckpt" / "tiny" / "best.pt", tmp / "dev.parquet", tmp / "out", beam=3
    )
    assert beamed["cer"] < 0.05 and beamed["beam"] == 3
    assert (tmp / "out" / "dev_beam3_metrics.json").exists()

    short_units = evaluate_checkpoint(
        tmp / "ckpt" / "tiny" / "best.pt",
        tmp / "dev.parquet",
        tmp / "out",
        limit=1,
        max_unit_chars=5,
    )
    assert short_units["documents"] == 1 and short_units["max_unit_chars"] == 5
    assert (tmp / "out" / "dev_first1_units5_metrics.json").exists()

    test = pl.DataFrame(
        {
            "ID": ["a", "b"],
            "Franco": ["Keda Kowayes", "3SHAN 7aga"],
            "Egyptian": ["", ""],
        }
    )
    test.write_csv(tmp / "test.csv")
    submission = predict_file(
        tmp / "ckpt" / "tiny" / "best.pt", tmp / "test.csv", tmp / "sub.csv"
    )
    assert submission.columns == ["ID", "Egyptian"]
    assert submission["Egyptian"].to_list() == [
        "كده كويس",
        "عشان حاجة",
    ]  # Module 1 lowercased


def test_gpu_memory_cap_passes_a_device_number(monkeypatch):
    # torch raises ValueError for torch.device("cuda") without an index
    calls = []
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "set_per_process_memory_fraction",
        lambda fraction, device: calls.append(
            (fraction, torch.cuda._utils._get_device_index(device))
        ),
    )
    limit_gpu_memory(torch.device("cuda"), 0.9)
    limit_gpu_memory(torch.device("cuda:1"), 0.8)
    limit_gpu_memory(torch.device("cpu"))
    assert calls == [(0.9, 0), (0.8, 1)]


def test_ensemble_evaluate_and_predict(workspace):
    tmp, config_path = workspace
    Trainer(load_config(config_path, ["train.max_steps=300"])).train()
    lstm = ["model.type=lstm", "model.dec_hidden=64", "model.enc_hidden=32"]
    lstm += ["representation=char_word", "name=tiny_lstm", "train.max_steps=300"]
    Trainer(load_config(config_path, lstm)).train()
    pair = [tmp / "ckpt" / name / "best.pt" for name in ("tiny", "tiny_lstm")]

    metrics = evaluate_checkpoint(pair, tmp / "dev.parquet", beam=3)
    assert metrics["cer"] < 0.05
    out = tmp / "runs" / "tiny+tiny_lstm"  # the default folder
    assert (out / "dev_beam3_metrics.json").exists()
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    assert config["model"]["type"] == "ensemble"
    assert config["members"] == ["tiny", "tiny_lstm"]

    evaluate_checkpoint(pair, tmp / "dev.parquet", weights=[0.7, 0.3])
    assert (out / "dev_w0.7-0.3_metrics.json").exists()

    pl.DataFrame({"ID": ["a"], "Franco": ["keda kowayes"]}).write_csv(tmp / "t.csv")
    submission = predict_file(pair, tmp / "t.csv", tmp / "s.csv", beam=3)
    assert submission["Egyptian"].to_list() == ["كده كويس"]

    with pytest.raises(ValueError, match="more than one checkpoint"):
        evaluate_checkpoint(pair[0], tmp / "dev.parquet", weights=[1.0])


def test_ensemble_rejects_models_with_different_units(workspace):
    tmp, config_path = workspace
    WordTokenizer.fit(EGYPTIAN).save(tmp / "features" / "word" / "tgt")
    for name, representation in (("chars", "char"), ("words", "word")):
        overrides = [f"name={name}", f"representation={representation}"]
        Trainer(load_config(config_path, [*overrides, "train.max_steps=2"])).train()
    pair = [tmp / "ckpt" / name / "best.pt" for name in ("chars", "words")]
    with pytest.raises(ValueError, match="can't be combined"):
        evaluate_checkpoint(pair, tmp / "dev.parquet")
