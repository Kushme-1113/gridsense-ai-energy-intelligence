"""Configuration and structured logging for GridSense AI."""

import logging
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DEMO_DIR = BASE_DIR / "demo_data"
MODELS_DIR = BASE_DIR / "models"
CHARTS_DIR = BASE_DIR / "charts"
SQL_DIR = BASE_DIR / "sql"
MLRUNS_DIR = BASE_DIR / "mlruns"

UCI_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00321/LD2011_2014.txt.zip"

TRAIN_START = "2012-01-01"
TRAIN_END = "2014-06-30 23:00:00"
VAL_START = "2014-07-01 00:00:00"
VAL_END = "2014-09-30 23:00:00"
TEST_START = "2014-10-01 00:00:00"
TEST_END = "2014-12-31 23:00:00"


def get_logger(name: str) -> logging.Logger:
    """Return a consistently formatted structured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO))
    return logger
