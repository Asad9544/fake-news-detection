#!/usr/bin/env python3
"""Train and evaluate Fake News Detection models and export metrics & charts."""

from __future__ import annotations

import json
from pathlib import Path

from src.pipeline import train_and_save


def main() -> None:
    root = Path(__file__).resolve().parent
    metrics = train_and_save(root)
    print("Training & evaluation complete:")
    print(json.dumps(metrics["logistic_regression"], indent=2))
    print("Multinomial NB comparison:")
    print(json.dumps(metrics["multinomial_nb"], indent=2))


if __name__ == "__main__":
    main()
