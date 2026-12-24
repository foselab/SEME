"""Input handling: reads the sanitized CSV, encodes missing values and builds the runs of every generator.

Column types come from columns.yaml. A missing value is the category MISSING in a categorical column; in a numerical one
it is filled with the training median and marked in an additional categorical column, <column>_missing. The security
splits replicate split_dataset() of Synthetic-Data-Privacy/main.py.
"""
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

MISSING = "MISSING"
MODELS = {"tvae": "TVAE", "tabsyn": "TabSyn", "ctgan": "CTGAN", "copulagan": "CopulaGAN",
          "gaussiancopula": "GaussianCopula"}
SECURITY_MODELS = tuple(MODELS)   # every generator is trained on the security splits too
_INT_FLOAT = re.compile(r"[+-]?\d+(\.0*)?")


def _canon(value):
    if pd.isna(value):
        return MISSING
    s = str(value).strip()
    return str(int(float(s))) if _INT_FLOAT.fullmatch(s) else s


def _decimals(x):
    """Decimals of the observed values of a numerical column (None if more than 6)."""
    x = x.dropna()
    return next((d for d in range(7) if np.allclose(x, x.round(d), rtol=0, atol=1e-9)), None)


def check(df, cfg):
    """Stops before any training, naming everything to fix, when columns.yaml, the target of config.yaml and the
    dataset do not fit together."""
    types, target = cfg["columns"] or {}, cfg["target"]
    problems = {
        "columns.yaml: set numerical or categorical for the columns":
            [c for c in df if types.get(c) not in ("numerical", "categorical")],
        "columns.yaml: numerical, but with text or true/false in the dataset, the columns":
            [c for c in df if types.get(c) == "numerical"
             and (not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))],
        "config.yaml: target must be a column of the dataset that columns.yaml declares categorical, it is now":
            [] if target in df and types.get(target) == "categorical" else [target or "empty"],
        "data/dataset.csv: XGBoost (utility analysis) does not accept [ ] < in a column name, rename":
            [c for c in df if set(c) & set("[]<")],
    }
    errors = [f"{problem}: {', '.join(map(str, found))}" for problem, found in problems.items() if found]
    if errors:
        raise SystemExit("\n".join(errors))


def load(cfg):
    """Returns the full dataset (numerical missing values kept as NaN) and its schema."""
    df = pd.read_csv(cfg["input"])
    check(df, cfg)
    num, cat = [], []
    for c in df.columns:
        {"numerical": num, "categorical": cat}[cfg["columns"][c]].append(c)
    for c in num:
        missing = df[c].isna()
        if missing.any() and not missing.all():
            df[f"{c}_missing"] = np.where(missing, "1", "0")
            cat.append(f"{c}_missing")
    df[cat] = df[cat].map(_canon)
    return df, {"columns": list(df.columns), "num": num, "cat": cat, "target": cfg["target"],
                "decimals": {c: _decimals(df[c]) for c in num}}


def read_synthetic(path, schema):
    syn = pd.read_csv(path, dtype={c: str for c in schema["cat"]})
    syn[schema["cat"]] = syn[schema["cat"]].map(_canon)
    return syn[schema["columns"]]


def finalize(syn, schema):
    """Synthetic rows in the format of the real data: numerical values rounded to the decimals of the real column and
    missing where the generated indicator <col>_missing is 1 (the models learn the imputed values, not the gaps)."""
    for c in schema["num"]:
        if schema["decimals"][c] is not None:
            syn[c] = syn[c].round(schema["decimals"][c])
        if f"{c}_missing" in syn:
            syn.loc[syn[f"{c}_missing"] == "1", c] = np.nan
    return syn


def impute(num, train, *others):
    """Fills numerical missing values with the training median (0 for columns that are entirely missing)."""
    median = train[num].median().fillna(0)
    return [d.fillna(median) for d in (train, *others)]


def default_train(df, schema, cfg):
    """Training part of the default 80/10/10 split, stratified on the target when every class has 3+ rows."""
    rng = np.random.default_rng(cfg["seed"])
    y = df[schema["target"]]
    stratify = y.nunique() > 1 and y.value_counts().min() >= 3
    groups = [g.index.to_numpy() for _, g in df.groupby(y)] if stratify else [df.index.to_numpy()]
    rows = []
    for idx in groups:
        idx = idx.copy()
        rng.shuffle(idx)
        n_train = round(len(idx) * cfg["train_size"])
        rows.append(idx[:min(n_train, len(idx) - 2) if stratify else n_train])
    return df.loc[np.concatenate(rows)]


def security_splits(df, schema, cfg):
    """Yields (run id, train, holdout) for the 80/20 splits of the security protocol."""
    sec, y = cfg["security"], schema["target"]
    data = df
    for i, seed in enumerate(sec["split_seeds"], 1):
        data = data.sample(frac=1, random_state=seed).reset_index(drop=True)
        stratify = data[y] if data[y].value_counts().min() >= 2 else None
        train, holdout = train_test_split(data, train_size=sec["train_size"], stratify=stratify, random_state=seed)
        yield f"s{i:02d}", train, holdout


def default_run(df, schema, cfg):
    """(run id, imputed training set, rows to generate) of the default run of every generator."""
    return "default", impute(schema["num"], default_train(df, schema, cfg))[0], cfg["n_samples"]


def split_runs(df, schema, cfg):
    """[(run id, imputed training set, rows to generate)] of the security splits: as many rows as the training set."""
    return [(run_id, impute(schema["num"], train)[0], len(train))
            for run_id, train, _ in security_splits(df, schema, cfg)]
