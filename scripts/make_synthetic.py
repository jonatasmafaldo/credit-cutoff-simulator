"""Gera data/synthetic.csv com o schema do Give Me Some Credit (seed fixa)."""

import argparse
from pathlib import Path

from cutoff.data import DEFAULT_SEED, make_synthetic


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=Path("data/synthetic.csv"))
    args = parser.parse_args()

    df = make_synthetic(n=args.n, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    bad_rate = df["SeriousDlqin2yrs"].mean()
    print(f"{len(df):,} linhas -> {args.out} (bad rate {bad_rate:.2%})")


if __name__ == "__main__":
    main()
