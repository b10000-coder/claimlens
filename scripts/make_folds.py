"""Split train sets into two claim-disjoint folds for cross-fitting (DPO data).

Writes data/processed/{name}_f0/train.jsonl and {name}_f1/train.jsonl.
"""

from pathlib import Path

import typer

from claimlens.data.io import write_jsonl
from claimlens.training.dpo_data import split_folds
from claimlens.verifier.evaluate import load_examples


def main(data_dir: Path = Path("data/processed"), k: int = 2) -> None:
    for name in ("healthver", "scifact"):
        folds = split_folds(load_examples(data_dir, name, "train"), k)
        for i, fold in enumerate(folds):
            n = write_jsonl(data_dir / f"{name}_f{i}" / "train.jsonl", fold)
            print(f"{name}_f{i}/train: {n} examples, {len({ex.claim for ex in fold})} claims")


if __name__ == "__main__":
    typer.run(main)
