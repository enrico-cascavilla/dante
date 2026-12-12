"""Common interface for word-level models used by the constrained generator."""

from abc import ABC, abstractmethod
from pathlib import Path


class TokenModel(ABC):
    """A model that gives the probability of the next word, given the previous words"""

    name: str

    @abstractmethod
    def fit(self, verses: list[list[str]]) -> None:
        """learn from the training verses, each given as a list of words"""

    @abstractmethod
    def next_word_probs(self, context: list[str]) -> dict[str, float]:
        """Probability of each possible next word, given the words written so far"""

    @abstractmethod
    def save(self, directory: Path) -> None:
        """Write the trained model to a directory"""

    @classmethod
    @abstractmethod
    def load(cls, directory: Path) -> "TokenModel":
        """Read a trained model from a directory"""
