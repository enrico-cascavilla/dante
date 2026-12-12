"""Unigram (bag of words) model: each next word is drawn by its frequency, ignoring context."""

import json
from collections import Counter
from pathlib import Path

from dante_gen.models.base import TokenModel

COUNTS_FILE = "counts.json"


class Unigram(TokenModel):
    """Bag of words: the probability of a word is its frequency in the training verses."""

    name = "unigram"

    def __init__(self) -> None:
        self.counts: Counter[str] = Counter()
        self.probs: dict[str, float] = {}

    def fit(self, verses: list[list[str]]) -> None:
        self._set_counts(Counter(word for verse in verses for word in verse))

    def _set_counts(self, counts: Counter[str]) -> None:
        total = sum(counts.values())
        self.counts = counts
        self.probs = {word: count / total for word, count in counts.items()}

    def next_word_probs(self, context: list[str]) -> dict[str, float]:
        """The same word frequencies whatever the context: a bag of words has no memory"""
        return self.probs

    def save(self, directory: Path) -> None:
        """Write the word counts to a JSON file in the directory"""
        directory.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.counts, ensure_ascii=False, indent=2)
        (directory / COUNTS_FILE).write_text(text, encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "Unigram":
        """Rebuild a trained model from the word counts saved in the directory"""
        counts = json.loads((directory / COUNTS_FILE).read_text(encoding="utf-8"))
        model = cls()
        model._set_counts(Counter(counts))
        return model
