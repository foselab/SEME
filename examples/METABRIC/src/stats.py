"""Statistical analysis of the default synthetic dataset of every generator against the real dataset:

- correlation error, Pearson correlation matrices of the numerical columns, D = C_synthetic - C_real: Frob (Frobenius
  norm of D), MAE and RMSE (off-diagonal pairs i < j);
- distribution error, distance of every column (KS for the numerical columns, TVD for the categorical ones): its Mean
  and Median over the columns;
- Score: the correlation error (MAE) and the distribution error (Mean) after min-max normalization over the generators,
  averaged (0 = best generator on both, 1 = worst on both; lower is better).

    python -m src.stats    # this step only, on the synthetic datasets already in runs/synthetic
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from . import data


CORRELATION_ERROR, DISTRIBUTION_ERROR = "MAE", "Mean"   # the two errors combined by the Score


def compare(real, syn):
    """Correlation error of the numerical columns."""
    d = np.nan_to_num(syn.corr().to_numpy() - real.corr().to_numpy())
    pairs = d[np.triu_indices_from(d, k=1)]
    return {"Frob": np.sqrt((d ** 2).sum()), "MAE": np.abs(pairs).mean(), "RMSE": np.sqrt((pairs ** 2).mean())}


def distribution_error(metrics):
    """Mean and median over the columns of their distance (KS if numerical, TVD if categorical) from per_column()."""
    m = metrics.reindex(columns=["KS", "TVD"])
    distance = m["KS"].fillna(m["TVD"]).dropna()
    return {"Mean": distance.mean(), "Median": distance.median()}


def minmax(x):
    span = x.max() - x.min()
    return (x - x.min()) / span if span > 0 else x * 0


def score(table):
    """Correlation and distribution error after min-max normalization over the generators, averaged (lower is
    better)."""
    return (minmax(table[CORRELATION_ERROR]) + minmax(table[DISTRIBUTION_ERROR])) / 2


def per_column(real, syn, num, cat):
    """Distance of every synthetic column from the real one: KS (numerical, empty with fewer than 2 values) or TVD
    (categorical)."""
    rows = {}
    for c in num:
        r, s = real[c].dropna(), syn[c].dropna()
        if len(r) < 2 or len(s) < 2:
            continue
        rows[c] = {"KS": ks_2samp(r, s).statistic}
    for c in cat:
        p, q = real[c].value_counts(normalize=True), syn[c].value_counts(normalize=True)
        rows[c] = {"TVD": 0.5 * p.subtract(q, fill_value=0).abs().sum()}
    return pd.DataFrame(rows).T.reindex(num + cat)


def run(cfg, df, schema):
    num, cat, syn_dir = schema["num"], schema["cat"], cfg["work_dir"] / "synthetic"
    synthetic = {name: data.read_synthetic(syn_dir / f"{model}_default.csv", schema)
                 for model, name in data.MODELS.items()}
    table = pd.DataFrame({name: {**compare(df[num], s[num]), **distribution_error(per_column(df, s, num, cat))}
                          for name, s in synthetic.items()}).T
    table["Score"] = score(table)
    return table.map("{:.4f}".format)


if __name__ == "__main__":
    import warnings

    import main

    warnings.filterwarnings("ignore")
    config = main.load_config()
    real, schema_ = data.load(config)
    print(run(config, real, schema_).to_string())
