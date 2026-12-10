"""Egyptian Franco (Arabizi) to Arabic-script preprocessing and evaluation.

Library modules:
    normalize         Module 1 - deterministic normalization
    script_detection  Unicode script detection and tokenization
    clean             Module 2 - token-level paired cleaning
    segment           line layout, segmentation and reassembly
    clusters          Module 3 cluster audit (TA note 6)
    split             leakage-safe document split
    metrics           CER / WER / exact match as the TA scores them
    pipeline          shared training / inference entry points
    corpus            corpus-level stages run by scripts/run_preprocessing.py
"""

from loguru import logger

# Libraries stay silent unless the application opts in (see log.configure_logging).
logger.disable(__name__)
