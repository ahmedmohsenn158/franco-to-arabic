# Franco (Arabizi) → Egyptian Arabic

This project converts Egyptian Franco (Arabizi, Latin script with digits such as 3, 7 and 5) into Egyptian Arabic script.

- The models are trained from scratch on the provided parallel corpus only.
- The test set is made of whole documents, scored by CER (WER and exact match are also reported).

## Repository layout

| Path | Contents |
|---|---|
| `src/franco_to_arabic/` | Preprocessing (normalize, clean, segment, split), metrics, and the inference entry points in `pipeline.py` |
| `src/franco_to_arabic/features/` | Feature representations: tokenizers, embeddings, char n-grams, on-the-fly dataset |
| `scripts/` | `prepare_dataset.py` → `run_preprocessing.py` → `build_features.py` |
| `artifacts/features/` | Fitted tokenizers and the feature report (committed) |
| `reports/` | Preprocessing guide and feature-representation design |
| `tests/` | `pytest` suite |

The dataset and everything derived from it (`data/`) are **not** in git. Each machine regenerates them from the raw CSV. The pipeline is deterministic (seed 454), so every machine gets the same splits.

## Setting up a training machine

You need Python 3.11, [uv](https://docs.astral.sh/uv/), about 12 GB of free disk space for `data/`, and the raw `dataset.csv`.

```bash
git clone https://github.com/ahmedmohsenn158/arabizi-to-arabic.git
cd arabizi-to-arabic
git checkout feature/feature-extraction
uv sync                      # add --extra demo for the Gradio demo

# GPU check (RTX 50xx / Blackwell needs a CUDA 12.8+ build of torch)
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If the check prints `False`, the CPU-only torch wheel was installed. This is the default on Windows. Reinstall torch from the CUDA index, for example:

```bash
uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/cu128
```

Then rebuild the data:

```bash
mkdir -p data/raw && cp /path/to/dataset.csv data/raw/dataset.csv

uv run python scripts/prepare_dataset.py      # CSV -> data/interim/dataset_refined.parquet (~1 min)
uv run python scripts/run_preprocessing.py    # Modules 1-3 -> data/processed/ (~15-20 min)
uv run pytest -q                              # all tests should pass
```

`run_preprocessing.py` prints its QA summary. A correct run gives exactly these segment counts:

| Split | Segments |
|---|---:|
| train | 5,867,638 |
| dev_select | 121,652 |
| dev_final | 123,597 |

The tokenizers in `artifacts/features/` were fitted on exactly this data, so there is no need to rebuild them. To rebuild them after a preprocessing change, run `uv run python scripts/build_features.py`; it takes about 3 minutes.

## Training (on the GPU machine)

Run every command from the repository root, using the Python that has the requirements installed (for example `& $CONDA_PY` in PowerShell).

```bash
git fetch origin
git checkout feature/model-training
git pull

python scripts/run_queue.py --reduced     # m1_char, m2_char, m1_word, m1_char_word, m1_char_onehot
python scripts/run_queue.py --full        # then the subword runs
python scripts/summarize_runs.py          # dev_select table (also artifacts/runs/summary.md)
```

**Each run shows a progress bar over its whole budget, with the remaining time** (one epoch by default). Every 4,000 steps it prints the whole-document CER on a fixed set of 1,000 dev_select documents. At the end it scores the best checkpoint on all of dev_select.

**Stopping and resuming:**
- **Ctrl+C** saves `last.pt`. Running the same command again resumes from that step.
- `run_queue.py` skips runs that are already finished.

**One run, or a changed setting:**

```bash
python scripts/train.py --config configs/m2_char.yaml
python scripts/train.py --config configs/m2_char.yaml --set train.epochs=3 --set name=m2_char_3ep
```

To follow the training curves, run `tensorboard --logdir artifacts/runs`.

**Disk use per run** (`artifacts/checkpoints/<run>/`, not committed): about 0.6 GB for the character models and 1.8 GB for `m1_word`, which has 115M parameters because of its 50k-word vocabulary.

| Config | Model | Representation |
|---|---|---|
| `m1_char` | M1: BiLSTM + attention | Trainable characters (main) |
| `m1_char_onehot` | M1 | One-hot characters |
| `m1_word` | M1 | Top-50k words |
| `m1_subword_8k`, `m1_subword_2k` | M1 | BPE subwords |
| `m1_char_word` | M1 | Characters + word + position in word |
| `m2_char` | M2: Transformer | Trainable characters |

## Kaggle submission

```bash
python scripts/predict.py --checkpoint artifacts/checkpoints/<run>/best.pt \
    --input path/to/test.csv --output artifacts/predictions/submission.csv
```

The input can be CSV or parquet, with `ID` and `Franco` columns. The output has the columns `ID` and `Egyptian`. Each document goes through the same path as training: Module 1 normalization, splitting into units, the model, then reassembly with the blank-line rule. Fields containing line breaks are quoted in the CSV.

To score any checkpoint on a split, run `python scripts/evaluate.py --checkpoint <path>`; it uses dev_select by default.

## Evaluation protocol

- **Model selection:** `dev_select`, scored as whole documents. Each document goes through `preprocess_test_source` → the model → `postprocess_document` → `metrics.evaluate`.
- **Final score:** `dev_final`, scored once at the end.
- **Test inputs:** handled by the same `preprocess_test_source` entry point.
