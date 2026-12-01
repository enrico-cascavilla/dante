"""Split the clean corpus into train, validation and test sets.

Units (cantos for the Commedia, chapters for the Vita Nuova) are never split:
all verses of a unit go to the same set, so no text leaks between sets.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from dante_gen.data import build_corpus

logger = logging.getLogger(__name__)

COMMEDIA = "divina_commedia"


def assign_split(unit_number: int, test_every: int, val_offset: int) -> str:
    """Return "train", "val" or "test" for a unit, from its number.

    Units divisible by ``test_every`` go to test, units whose remainder
    is ``val_offset`` go to validation, all the others to train.
    """

    reminder = unit_number % test_every
    if reminder == 0:
        return "test"
    if reminder == val_offset:
        return "val"
    return "train"


def add_split(
    corpus: pd.DataFrame, test_every: int, val_offset: int, seed: int
) -> pd.DataFrame:
    """Return a copy of the corpus with a split column, assigned by section number."""

    splits = corpus["section"].map(
        lambda section: assign_split(section, test_every, val_offset)
    )

    logger.info("Rows per split: %s", splits.value_counts().to_dict())
    return corpus.assign(split=splits)


def unit_id(corpus: pd.DataFrame) -> pd.Series:
    """Return an id shared by all rows of the same canto (Commedia) or chapter (Vita Nuova)."""
    cantica = corpus["poem_type"].where(corpus["work"] == COMMEDIA, "")
    return corpus["work"] + "|" + cantica + "|" + corpus["section"].astype(str)


def add_train_order(corpus: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Add "train_order": each train unit's position in a fixed shuffle, scaled to [0, 1).

    The training subset with fraction f is the train rows with train_order < f,
    so smaller subsets are always contained in larger ones. Val and test rows get NaN.
    """
    ids = unit_id(corpus)
    train_ids = ids[corpus["split"] == "train"].unique()
    shuffled = np.random.default_rng(seed).permutation(train_ids)
    order = {unit: i / len(shuffled) for i, unit in enumerate(shuffled)}
    return corpus.assign(train_order=ids.map(order))


def prepare_corpus(
    raw_dir: Path, test_every: int, val_offset: int, seed: int
) -> pd.DataFrame:
    """Build the clean corpus and add the "split" and "train_order" columns."""
    corpus = build_corpus(raw_dir)
    corpus = add_split(corpus, test_every, val_offset, seed)
    return add_train_order(corpus, seed)
