"""Tests for the train/val/test split and the training subsets"""

import pandas as pd
import pytest

from dante_gen.prepare import add_split, add_train_order, assign_split, unit_id


@pytest.mark.parametrize(
    ("unit_number", "expected"),
    [(10, "test"), (30, "test"), (5, "val"), (25, "val"), (1, "train"), (34, "train")],
)
def test_assign_split(unit_number: int, expected: str) -> None:
    assert assign_split(unit_number, test_every=10, val_offset=5) == expected


@pytest.fixture
def small_corpus() -> pd.DataFrame:
    """Ten rows from seven units: Commedia cantos and Vita Nuova chapters"""
    rows = [
        ("divina_commedia", "Inferno", 1),
        ("divina_commedia", "Inferno", 1),
        ("divina_commedia", "Inferno", 5),
        ("divina_commedia", "Inferno", 10),
        ("divina_commedia", "Purgatorio", 10),
        ("divina_commedia", "Purgatorio", 10),
        ("divina_commedia", "Paradiso", 3),
        ("vita_nuova", "prose", 3),
        ("vita_nuova", "sonetto", 3),
        ("vita_nuova", "prose", 7),
    ]
    return pd.DataFrame(rows, columns=["work", "poem_type", "section"])


def test_unit_id_separates_cantos_with_same_number(small_corpus: pd.DataFrame) -> None:
    ids = unit_id(small_corpus)
    assert ids[3] != ids[4]


def test_unit_id_keeps_vita_nuova_chapter_together(small_corpus: pd.DataFrame) -> None:
    ids = unit_id(small_corpus)
    assert ids[7] == ids[8]


@pytest.fixture
def split_corpus(small_corpus: pd.DataFrame) -> pd.DataFrame:
    """The small corpus with the "split" column."""
    return add_split(small_corpus, test_every=10, val_offset=5, seed=0)


def test_add_split_assigns_expected_splits(split_corpus: pd.DataFrame) -> None:
    assert split_corpus["split"].tolist() == [
        "train",
        "train",
        "val",
        "test",
        "test",
        "test",
        "train",
        "train",
        "train",
        "train",
    ]


def test_add_split_does_not_modify_input(small_corpus: pd.DataFrame) -> None:
    add_split(small_corpus, test_every=10, val_offset=5, seed=0)
    assert "split" not in small_corpus.columns


def test_train_order_only_on_train_rows(split_corpus: pd.DataFrame) -> None:
    corpus = add_train_order(split_corpus, seed=0)
    is_train = corpus["split"] == "train"
    assert corpus.loc[is_train, "train_order"].between(0, 1, inclusive="left").all()
    assert corpus.loc[~is_train, "train_order"].isna().all()


def test_train_order_same_for_all_rows_of_a_unit(split_corpus: pd.DataFrame) -> None:
    corpus = add_train_order(split_corpus, seed=0)
    train = corpus[corpus["split"] == "train"]
    assert (train.groupby(unit_id(train))["train_order"].nunique() == 1).all()


def test_train_order_is_reproducible(split_corpus: pd.DataFrame) -> None:
    first = add_train_order(split_corpus, seed=0)
    second = add_train_order(split_corpus, seed=0)
    pd.testing.assert_series_equal(first["train_order"], second["train_order"])
