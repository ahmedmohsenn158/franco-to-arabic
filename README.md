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

The tokenizers in `artifacts/features/` were fitted on exactly this data, so there is no need to rebuild them. To rebuild them after a preprocessing change, run `uv run python scripts/build_features.py`; it takes about 10 minutes.

## Evaluation protocol

- **Model selection:** `dev_select`, scored as whole documents. Each document goes through `preprocess_test_source` → the model → `postprocess_document` → `metrics.evaluate`.
- **Final score:** `dev_final`, scored once at the end.
- **Test inputs:** handled by the same `preprocess_test_source` entry point.
