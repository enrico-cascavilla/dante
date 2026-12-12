"""Tests for the unigram (bag of words) model."""

from pathlib import Path

import pytest

from dante_gen.models.unigram import Unigram

VERSES = [["nel", "mezzo", "del", "cammin"], ["nel", "buio"]]


@pytest.fixture
def model() -> Unigram:
    """A unigram trained on two tiny verses."""
    trained = Unigram()
    trained.fit(VERSES)
    return trained


def test_probs_are_word_frequencies(model: Unigram) -> None:
    assert model.probs["nel"] == pytest.approx(2 / 6)
    assert model.probs["buio"] == pytest.approx(1 / 6)


def test_probs_sum_to_one(model: Unigram) -> None:
    assert sum(model.probs.values()) == pytest.approx(1.0)


def test_context_is_ignored(model: Unigram) -> None:
    assert model.next_word_probs([]) == model.next_word_probs(["nel", "mezzo"])


def test_untrained_model_has_no_words() -> None:
    assert Unigram().next_word_probs([]) == {}


def test_save_and_load_give_the_same_model(model: Unigram, tmp_path: Path) -> None:
    model.save(tmp_path)
    loaded = Unigram.load(tmp_path)
    assert loaded.probs == model.probs
