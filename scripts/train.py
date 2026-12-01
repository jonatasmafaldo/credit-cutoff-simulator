"""Treina o baseline e salva os scores do conjunto de teste em parquet.

Usa data/synthetic.csv por padrão; para o dado real: --data data/cs-training.csv
"""

import argparse
from pathlib import Path

from cutoff.data import load_gmsc
from cutoff.model import save_scores, train_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/synthetic.csv"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/scores.parquet"))
    args = parser.parse_args()

    result = train_baseline(load_gmsc(args.data))
    save_scores(result.test_scores, args.out)
    print(f"AUC treino {result.train_auc:.3f} | AUC teste {result.test_auc:.3f}")
    print(f"KS teste {result.test_ks:.3f}")
    print(f"{len(result.test_scores):,} scores de teste -> {args.out}")


if __name__ == "__main__":
    main()
