"""Build the clean corpus with splits and write it to data/processed/."""

import logging
from pathlib import Path

import yaml

from dante_gen.prepare import prepare_corpus

PARAMS = Path("params.yaml")
RAW_DIR = Path("data/raw")
OUTPUT = Path("data/processed/corpus.parquet")

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    params = yaml.safe_load(PARAMS.read_text())["prepare"]
    corpus = prepare_corpus(
        RAW_DIR, params["test_every"], params["val_offset"], params["seed"]
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    corpus.to_parquet(OUTPUT, index=False)
    logger.info("Wrote %d rows to %s", len(corpus), OUTPUT)


if __name__ == "__main__":
    main()
