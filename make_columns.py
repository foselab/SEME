"""Writes a first version of the list of columns.yaml from data/dataset.csv, below the comments of the file: text
columns and integer columns with at most MAX_LEVELS distinct values (codes) are categorical, every other column is
numerical. The columns that already have a type keep it. Check the result by hand.

    python make_columns.py
"""
from itertools import takewhile
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
MAX_LEVELS = 10


def column_type(x):
    x = x.dropna()
    if not pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x):
        return "categorical"
    if not x.empty and (x % 1 == 0).all() and x.nunique() <= MAX_LEVELS:
        return "categorical"
    return "numerical"


def main():
    path = ROOT / "columns.yaml"
    text = path.read_text()
    comments = "".join(takewhile(lambda line: line.startswith("#") or not line.strip(), text.splitlines(True)))
    known = yaml.safe_load(text) or {}
    df = pd.read_csv(ROOT / "data" / "dataset.csv")
    types = {c: known.get(c) or column_type(df[c]) for c in df.columns}
    path.write_text(comments + yaml.safe_dump(types, sort_keys=False, allow_unicode=True))
    for kind in ("numerical", "categorical"):
        print(f"{kind}: {', '.join(c for c, t in types.items() if t == kind)}")
    print("Written to columns.yaml: check the types, then set `target` in config.yaml")


if __name__ == "__main__":
    main()
