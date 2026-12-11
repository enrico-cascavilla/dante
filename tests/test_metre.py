"""Tests for the metrical syllable counter."""

from pathlib import Path

import pandas as pd
import pytest

from dante_gen.metre import is_hendecasyllable, verse_syllables, word_syllables

CORPUS = Path("data/processed/corpus.parquet")


@pytest.mark.parametrize(
    ("word", "expected"),
    [("mezzo", 2), ("poeta", 3), ("lieto", 2), ("paüra", 3), ("gli", 1), ("l", 0)],
)
def test_word_syllables(word: str, expected: int) -> None:
    assert word_syllables(word) == expected


@pytest.mark.parametrize(
    "verse",
    [
        "Nel mezzo del cammin di nostra vita",  # no synalepha
        "mi ritrovai per una selva oscura",  # synalepha: selva_oscura
        "de l'alta luce che da sé è vera.",  # no synalepha after a stressed vowel
        'Per montar sù dirittamente vai".',  # verse ending on a diphthong
    ],
)
def test_verse_syllables_on_dante(verse: str) -> None:
    assert verse_syllables(verse) == 11


@pytest.mark.xfail(reason="'via' is a hiatus (vì-a) the rules cannot see", strict=True)
def test_known_limitation_unwritten_stress() -> None:
    assert verse_syllables("ché la diritta via era smarrita.") == 11


def test_is_hendecasyllable_tolerance() -> None:
    ten_syllables = "ché la diritta via era smarrita."
    assert is_hendecasyllable(ten_syllables, tolerance=1)
    assert not is_hendecasyllable(ten_syllables, tolerance=0)


def test_accuracy_on_commedia() -> None:
    if not CORPUS.exists():
        pytest.skip("run `uv run dvc pull` or `uv run dvc repro` first")
    corpus = pd.read_parquet(CORPUS)
    verses = corpus.loc[corpus["work"] == "divina_commedia", "text"]
    accuracy = (verses.map(verse_syllables) == 11).mean()
    assert accuracy >= 0.80
