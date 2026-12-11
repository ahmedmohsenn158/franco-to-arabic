"""Training, evaluation and prediction for the sequence-to-sequence models.

config       YAML configs with inheritance and --set overrides
trainer      Trainer: the training loop (tqdm ETA, resumable)
loss         sequence_loss: label smoothing, chunked for large vocabularies
translator   Translator: batched greedy decoding of units and documents
evaluation   evaluate_checkpoint (dev splits), predict_file (Kaggle submission)
checkpoint   saving / loading checkpoints
"""

from pathlib import Path


def setup_logging(log_file: str | Path | None = None, level: str = "INFO") -> None:
    """Console logs go through tqdm.write so they don't break the progress bars."""
    from loguru import logger
    from tqdm.auto import tqdm

    logger.remove()
    logger.add(
        lambda message: tqdm.write(message, end=""),
        level=level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | {message}",
        colorize=True,
    )
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        # INFO, not DEBUG: the pipeline logs one DEBUG line per evaluated document.
        logger.add(log_file, level="INFO", encoding="utf-8", rotation="20 MB")
    logger.enable("franco_to_arabic")
