"""Clinical analyses of the METABRIC example, on the real dataset and on the default synthetic dataset of
every generator: the numbers behind the METABRIC figures of the paper, drawn by src/plots.py. Each one prints a table
and saves its values, with all their digits, in runs/clinical/:

1. groups.csv: percentage of the patients in every NPI group, its difference from the real data and the number of
   patients it is computed on (all of them);
2. relapse.csv: percentage of the patients with relapse in every NPI group, its difference from the real data and the
   number of patients it is computed on (those of the group with a known status);
3. cumulative_incidence.csv: cumulative incidence (CIF) of relapse in every NPI group, Aalen-Johansen with death from
   other causes as competing event, with the 95% CI of the real data: the whole curves, the table shows some years;
4. fine_gray.csv: hazard ratios of the tumour grade in the multivariate Fine-Gray model of relapse. Every synthetic
   dataset is cut to a random batch as large as the real one, so that CIs and p-values come from equal sample sizes;
5. radar.csv: distance of every generator from the real data on ten statistical, clinical and privacy indicators, and
   the same distance scaled over the generators. The privacy indicators need runs/security.csv (main.py --security).

Groups, endpoint and model are described in the `clinical` section of config.yaml.

    python -m src.clinical    # this step only, on the synthetic datasets already in runs/synthetic
"""
import re

import numpy as np
import pandas as pd
from lifelines import AalenJohansenFitter
from scipy.stats import norm

from . import data, stats

HORIZONS = (2, 5, 8)                 # years at which the radar compares the cumulative incidences
YEARS = (2, 5, 8, 10, 15, 20)        # years of the printed cumulative incidences
MIN_GROUP = 5                        # smallest group with a cumulative incidence
HR_RANGE = (1e-2, 1e2)               # hazard ratios outside it (degenerate fits) are clipped in the radar
ATTACKS = ["DOMIAS", "Distance MIA", "Distribution MIA", "Monte Carlo MIA"]    # privacy indicators of the radar
_CONDITION = re.compile(r"\s*(<=|>=|<|>|==|!=)\s*(-?\d+(?:\.\d+)?)\s*")
_OPS = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal, "==": np.equal,
        "!=": np.not_equal}


# --------------------------------------------------------------------------------------------------------------------
# columns of config.yaml
# --------------------------------------------------------------------------------------------------------------------
def keys(values):
    """Values of config.yaml in the canonical form of the categorical columns (1 and '1.0' -> '1')."""
    return [data._canon(v) for v in values]


def categories(df, col):
    """Canonical values of a categorical column, NaN where missing."""
    return df[col].map(data._canon).replace(data.MISSING, np.nan)


def groups(df, spec):
    """Group of every row, NaN where it is missing or not one of the levels."""
    g = categories(df, spec["group"]["column"])
    return g.where(g.isin(keys(spec["group"]["levels"])))


def condition(df, col, rule):
    """Rows meeting `rule` (a list of values, or a comparison such as '< 70') and rows where `col` is known."""
    if isinstance(rule, str):
        op, value = _CONDITION.fullmatch(rule).groups()
        x = pd.to_numeric(df[col], errors="coerce")
        return _OPS[op](x, float(value)), x.notna()
    x = categories(df, col)
    return x.isin(keys(rule)), x.notna()


def endpoint(df, spec):
    """Time and event (1 of interest, 2 competing, 0 censored) of a time-to-event endpoint: the first event of interest
    or competing event that happened (ties go to the event of interest), else censoring at the latest follow-up of the
    events of interest. Negative times are invalid (NaN)."""
    def time(col):
        t = pd.to_numeric(df[spec["times"][col]], errors="coerce").to_numpy(float)
        return np.where(t >= 0, t, np.nan)

    def first(sources):
        t = np.full(len(df), np.inf)
        for col, codes in (sources or {}).items():
            happened = categories(df, col).isin(keys(codes)).to_numpy() & np.isfinite(time(col))
            t = np.where(happened, np.fmin(t, time(col)), t)
        return t

    t1, t2 = first(spec["event"]), first(spec.get("competing"))
    censor = pd.DataFrame({c: time(c) for c in spec["event"]}).max(axis=1).to_numpy(float)
    event = np.where(np.isfinite(t1) & (t1 <= t2), 1, np.where(np.isfinite(t2), 2, 0))
    return np.where(event == 1, t1, np.where(event == 2, t2, censor)), event


def design(df, predictors):
    """Columns of the multivariate model, one per term ('<variable>: <term>'): 1 where the condition {column: condition}
    holds and 0 where it does not, or the values of a numerical column (term: column name); NaN where the column is
    missing."""
    x = {}
    for variable, terms in predictors.items():
        for term, rule in terms.items():
            if isinstance(rule, str):
                x[f"{variable}: {term}"] = pd.to_numeric(df[rule], errors="coerce").to_numpy(float)
            else:
                met, known = condition(df, *next(iter(rule.items())))
                x[f"{variable}: {term}"] = np.where(np.asarray(known, bool), np.asarray(met, float), np.nan)
    return pd.DataFrame(x)


# --------------------------------------------------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------------------------------------------------
def aalen_johansen(time, event, causes):
    """Aalen-Johansen cumulative incidence of every cause (other events are censored): times from 0, CIF by cause."""
    ok = np.isfinite(time)
    time, event = time[ok], event[ok]
    is_event = np.isin(event, causes)
    t = np.unique(time[is_event])
    if len(t) == 0:
        return np.zeros(1), {c: np.zeros(1) for c in causes}
    at_risk = len(time) - np.searchsorted(np.sort(time), t)

    def count(mask):
        return np.bincount(np.searchsorted(t, time[mask]), minlength=len(t))

    surv_before = np.r_[1.0, np.cumprod(1 - count(is_event) / at_risk)[:-1]]
    return np.r_[0.0, t], {c: np.r_[0.0, np.cumsum(surv_before * count(event == c) / at_risk)] for c in causes}


def cif_at(t, cif, years):
    return float(cif[max(np.searchsorted(t, years, side="right") - 1, 0)])


def cif_with_ci(years, event, seed):
    """Aalen-Johansen CIF of event 1 (event 2 competing) with its 95% CI (lifelines)."""
    if (event == 1).sum() == 0:
        return np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1)
    aj = AalenJohansenFitter(alpha=0.05, calculate_variance=True, seed=seed)
    aj.fit(years, event, event_of_interest=1)
    t, cif = aj.cumulative_density_.index.to_numpy(float), aj.cumulative_density_.iloc[:, 0].to_numpy(float)
    var = aj.variance_.to_numpy(float).ravel()
    se = np.sqrt(np.clip(np.where(np.isfinite(var), var, 0), 0, None))
    return t, cif, np.maximum(0, cif - 1.96 * se), np.minimum(1, cif + 1.96 * se)


def censoring_km(times, events):
    """Kaplan-Meier estimate of the censoring distribution (event 0), starting at (0, 1)."""
    u = np.unique(times)
    at_risk = len(times) - np.searchsorted(np.sort(times), u)
    n_censored = np.bincount(np.searchsorted(u, times[events == 0]), minlength=len(u))
    return np.r_[0.0, u], np.r_[1.0, np.cumprod(1 - n_censored / at_risk)]


def surv_before(t, km_t, km_s):
    i = np.searchsorted(km_t, t, side="left") - 1
    return np.where(i < 0, 1.0, km_s[np.clip(i, 0, None)])


def ipcw(t, times, competing, km, g_obs):
    """IPCW weights at time t: 1 for the subjects at risk, G(t-)/G(T_i-) for those with an earlier competing event."""
    w = (times >= t).astype(float)
    late = (times < t) & competing
    w[late] = surv_before(t, *km) / g_obs[late]
    return w, (times >= t) | late


def fine_gray(times, events, x):
    """Fine-Gray subdistribution hazard model (Fine & Gray 1999) as cmprsk::crr: Newton-Raphson on the partial
    likelihood with IPCW weights (Breslow ties, Kaplan-Meier of the censoring at t-), robust standard errors
    (fine_gray_variance): (beta, standard errors)."""
    km = censoring_km(times, events)
    g_obs = np.maximum(surv_before(times, *km), 1e-12)
    event_times = np.unique(times[events == 1])
    ridge = 1e-9 * np.eye(x.shape[1])

    def loglik_score_info(beta):
        exp_eta = np.exp(np.clip(x @ beta, -50, 50))
        ll, score, info = 0.0, np.zeros(len(beta)), np.zeros((len(beta), len(beta)))
        for t in event_times:
            is_event = (times == t) & (events == 1)
            w, risk = ipcw(t, times, events == 2, km, g_obs)
            we, xr = w[risk] * exp_eta[risk], x[risk]
            s0 = we.sum()
            if s0 <= 0:
                continue
            s1, s2 = (xr * we[:, None]).sum(axis=0), xr.T @ (xr * we[:, None])
            ll += float((x[is_event] @ beta).sum() - is_event.sum() * np.log(s0))
            score += x[is_event].sum(axis=0) - is_event.sum() * s1 / s0
            info += is_event.sum() * (s2 / s0 - np.outer(s1 / s0, s1 / s0))
        return ll, score, info

    beta = np.zeros(x.shape[1])
    for _ in range(100):
        ll, score, info = loglik_score_info(beta)
        delta = np.linalg.lstsq(info + ridge, score, rcond=None)[0]
        if np.linalg.norm(delta) < 1e-8:
            break
        step = 1.0
        while step >= 1e-4 and not loglik_score_info(beta + step * delta)[0] >= ll - 1e-10:
            step /= 2
        beta = beta + (step if step >= 1e-4 else 0.1) * delta
    se = np.sqrt(np.maximum(np.diag(fine_gray_variance(times, events, x, beta, km, g_obs)), 0))
    return beta, se


def fine_gray_variance(times, events, x, beta, km, g_obs):
    """Robust (sandwich) covariance of the Fine-Gray coefficients, as cmprsk::crr (Fine & Gray 1999, section 3;
    Fortran routine crrvv): I^-1 [sum_i (eta_i + psi_i)(eta_i + psi_i)^T] I^-1, with I the information, eta_i the score
    residual of subject i and psi_i its term from the estimated censoring distribution G:
        eta_i = sum_j (x_i - xbar_j) [dN_i(t_j) - w_i(t_j) exp(x_i b) dL_j],   dL_j = d_j / S0_j
        psi_i = 1[i censored] q(T_i) / pi(T_i) - sum_{censoring times u <= T_i} c(u) q(u) / pi(u)^2
        q(u)  = sum_{t_j >= u} dL_j sum_{competing k, T_k < u} w_k(t_j) exp(x_k b) (x_k - xbar_j)
    t_j: distinct times of the event of interest (d_j events), S0_j and xbar_j: weighted sum of exp(x b) and weighted
    mean of x over the risk set at t_j, w: IPCW weights, pi(u): subjects with T >= u, c(u): subjects censored at u."""
    n, p = x.shape
    exp_eta = np.exp(np.clip(x @ beta, -50, 50))
    competing = events == 2
    comp = np.flatnonzero(competing)
    comp = comp[np.argsort(times[comp], kind="stable")]        # competing subjects by time
    event_times = np.unique(times[events == 1])
    info, eta = np.zeros((p, p)), np.zeros((n, p))
    # q terms of every event time, cumulated over the competing subjects by time: cum_q[j, r] = sum of the first r
    cum_q = np.zeros((len(event_times) + 1, len(comp) + 1, p))
    for j, t in enumerate(event_times):
        is_event = (times == t) & (events == 1)
        w, _ = ipcw(t, times, competing, km, g_obs)                # 0 outside the risk set
        we = w * exp_eta
        s0 = we.sum()
        if s0 <= 0:
            continue
        xbar, d = (x * we[:, None]).sum(axis=0) / s0, is_event.sum()
        info += d * (x.T @ (x * we[:, None]) / s0 - np.outer(xbar, xbar))
        dl = d / s0
        eta[is_event] += x[is_event] - xbar                        # dN part
        eta -= (dl * we)[:, None] * (x - xbar)                     # d Lambda part
        cum_q[j, 1:] = np.cumsum(dl * we[comp, None] * (x[comp] - xbar), axis=0)
    psi = np.zeros((n, p))
    cens_times, n_cens = np.unique(times[events == 0], return_counts=True)
    if len(cens_times) and len(comp) and len(event_times):
        later = np.cumsum(cum_q[::-1], axis=0)[::-1]               # later[j] = sum over the event times >= t_j
        q = later[np.searchsorted(event_times, cens_times, side="left"),
                  np.searchsorted(times[comp], cens_times, side="left")]
        at_risk = (n - np.searchsorted(np.sort(times), cens_times, side="left")).astype(float)
        cum = np.cumsum(n_cens[:, None] * q / at_risk[:, None] ** 2, axis=0)
        k = np.searchsorted(cens_times, times, side="right") - 1    # last censoring time <= T_i
        psi[k >= 0] = -cum[k[k >= 0]]
        cens = events == 0
        psi[cens] += q[k[cens]] / at_risk[k[cens], None]
    h = np.linalg.pinv(info + 1e-9 * np.eye(p))
    r = eta + psi
    return h @ (r.T @ r) @ h


# --------------------------------------------------------------------------------------------------------------------
# analyses
# --------------------------------------------------------------------------------------------------------------------
def group_shares(datasets, spec):
    """Percentage of the patients in every group and number of patients: two tables, datasets x groups."""
    levels = keys(spec["group"]["levels"])
    n = pd.DataFrame({name: dict.fromkeys(levels, len(d)) for name, d in datasets.items()}).T
    counts = pd.DataFrame({name: groups(d, spec).value_counts() for name, d in datasets.items()}).T
    return 100 * counts.reindex(columns=levels).fillna(0) / n, n


def relapse(datasets, spec):
    """Percentage of the patients with the event in every group, among those with a known status, and number of these
    patients: two tables, datasets x groups."""
    col, codes = next(iter(spec["endpoint"]["event"].items()))
    levels, rates, n = keys(spec["group"]["levels"]), {}, {}
    for name, d in datasets.items():
        met, known = condition(d, col, codes)
        by_group = met[known].groupby(groups(d, spec)[known])
        rates[name], n[name] = 100 * by_group.mean(), by_group.size()
    rates, n = (pd.DataFrame(table).T.reindex(columns=levels) for table in (rates, n))
    return rates, n.fillna(0).astype(int)


def follow_up(df, spec):
    """{group: (years, event)} of the endpoint, for the groups with at least MIN_GROUP patients."""
    time, event = endpoint(df, spec["endpoint"])
    years, group = time / spec["units_per_year"], groups(df, spec).to_numpy(object)
    rows = {g: (group == g) & np.isfinite(years) for g in keys(spec["group"]["levels"])}
    return {g: (years[r], event[r]) for g, r in rows.items() if r.sum() >= MIN_GROUP}


def cumulative_incidence(datasets, spec, seed):
    """CIF of the endpoint in every group: the curves (95% CI of the real data only) and the table at YEARS (%, a dash
    after the end of the follow-up)."""
    curves, table = [], {}
    patients = {name: follow_up(d, spec) for name, d in datasets.items()}
    for g in keys(spec["group"]["levels"]):
        for name in (n for n in datasets if g in patients[n]):
            years, event = patients[name][g]
            if name == "Real":
                t, cif, low, high = cif_with_ci(years, event, seed)
            else:
                t, cifs = aalen_johansen(years, event, (1, 2))
                cif, low, high = cifs[1], np.nan, np.nan
            curves.append(pd.DataFrame({"Group": g, "Dataset": name, "Years": t, "CIF": cif, "Low": low, "High": high}))
            cells = [f"{100 * cif_at(t, cif, y):.1f}" for y in YEARS]
            if name == "Real":
                cells = [f"{c} ({100 * cif_at(t, low, y):.1f}-{100 * cif_at(t, high, y):.1f})"
                         for c, y in zip(cells, YEARS)]
            table[g, name] = [c if y <= years.max() else "-" for c, y in zip(cells, YEARS)]
    return pd.concat(curves), pd.DataFrame(table, index=[f"{y} years" for y in YEARS]).T


def hazard_ratios(df, spec):
    """HR, 95% CI and p-value of every term of the multivariate Fine-Gray model, on the complete cases (no value for
    the terms that are constant in the data)."""
    time, event = endpoint(df, spec["endpoint"])
    x = design(df, spec["multivariate"]["predictors"])
    terms, keep = x.columns, np.isfinite(time) & x.notna().all(axis=1).to_numpy()
    x = x[keep].loc[:, x[keep].nunique() > 1]
    if x.shape[1] == 0 or not (event[keep] == 1).any():
        return pd.DataFrame(np.nan, index=terms, columns=["HR", "Low", "High", "p"])
    beta, se = fine_gray(time[keep], event[keep], x.to_numpy(float))
    beta = np.where(np.isfinite(beta) & np.isfinite(se) & (se > 0), beta, np.nan)
    with np.errstate(all="ignore"):
        return pd.DataFrame({"HR": np.exp(beta), "Low": np.exp(beta - 1.96 * se), "High": np.exp(beta + 1.96 * se),
                             "p": 2 * norm.sf(np.abs(beta / se))}, index=x.columns).reindex(terms)


def fine_gray_model(datasets, spec, seed):
    """hazard_ratios() of the variable `shown`, every synthetic dataset cut to a random batch of as many rows as the
    real one: one row per dataset and term."""
    n, shown = len(datasets["Real"]), spec["multivariate"]["shown"]
    terms = [f"{shown}: {t}" for t in spec["multivariate"]["predictors"][shown]]
    batches = {name: d if len(d) <= n else d.sample(n=n, random_state=seed).reset_index(drop=True)
               for name, d in datasets.items()}
    return pd.concat({name: hazard_ratios(d, spec).loc[terms] for name, d in batches.items()},
                     names=["Dataset", "Term"])


def radar(datasets, schema, cfg, rates, ratios):
    """Distance of every generator from the real data on every indicator of the radar, and the distances scaled from 0
    (the largest of the generators) to 1 (the smallest):
    - Numerical KS, Categorical TVD, Correlation MAE: mean over the columns and over their pairs, as in src/stats.py;
    - difference of the relapse percentage: absolute, mean over the groups;
    - Cumulative incidence: absolute difference of the CIF at HORIZONS, mean over the years and the groups;
    - Fine-Gray: absolute difference of the log hazard ratios of the variable shown, mean over its terms;
    - attacks: |median AUC-ROC over the security splits - 0.5|."""
    spec, real, names = cfg["clinical"], datasets["Real"], [n for n in datasets if n != "Real"]
    num, cat = schema["num"], schema["cat"]
    columns = {n: stats.per_column(real, datasets[n], num, cat) for n in names}
    cif = {}
    for name, d in datasets.items():
        curves = {g: aalen_johansen(*patients, (1, 2)) for g, patients in follow_up(d, spec).items()}
        cif[name] = pd.DataFrame({g: [cif_at(t, c[1], h) for h in HORIZONS] for g, (t, c) in curves.items()})
    log_hr = np.log(ratios["HR"].clip(*HR_RANGE)).unstack()
    table = pd.DataFrame({
        "Numerical KS": {n: columns[n]["KS"].mean() for n in names},
        "Correlation MAE": {n: stats.compare(real[num], datasets[n][num])["MAE"] for n in names},
        "Categorical TVD": {n: columns[n]["TVD"].mean() for n in names},
        f"{spec['endpoint']['label']} difference": (rates - rates.loc["Real"]).abs().mean(axis=1),
        "Cumulative incidence": {n: (cif[n] - cif["Real"]).abs().mean().mean() for n in names},
        f"{spec['multivariate']['shown']} Fine-Gray": (log_hr - log_hr.loc["Real"]).abs().mean(axis=1, skipna=False),
    }).reindex(names)
    security = cfg["work_dir"] / "security.csv"
    if security.exists():
        table = table.join((pd.read_csv(security).groupby("Generator")[ATTACKS].median() - 0.5).abs())
    else:
        print(f"\nRadar without the privacy indicators: {security} not found (main.py --security)")
    for c in table.columns[table.isna().any()]:
        print(f"\nRadar without {c}: no value for {', '.join(table.index[table[c].isna()])}")
    table = table.dropna(axis=1)
    low, high = table.min(), table.max()
    return table, ((high - table) / (high - low).where(high > low)).fillna(1.0)


def run(cfg, df, schema):
    """Prints the five tables and saves their values in runs/clinical/."""
    spec, seed, syn_dir, out = cfg["clinical"], cfg["seed"], cfg["work_dir"] / "synthetic", cfg["work_dir"] / "clinical"
    label, group = spec["endpoint"]["label"], spec["group"]["name"]
    datasets = {"Real": df, **{name: data.read_synthetic(syn_dir / f"{model}_default.csv", schema)
                               for model, name in data.MODELS.items()}}
    out.mkdir(parents=True, exist_ok=True)

    def show(title, table):
        table = table.rename_axis(columns=None).rename_axis([None] * table.index.nlevels)
        print(f"\n{title}\n{table.to_string()}", flush=True)

    def text(values, form, missing="-"):
        return values.map(lambda v: form.format(v) if np.isfinite(v) else missing)

    def percentages(title, rates, n, file):
        difference = rates - rates.loc["Real"]
        rates.add_suffix(" %").join([difference.add_suffix(" difference"), n.add_suffix(" n")]).to_csv(
            out / file, index_label="Dataset")
        table = text(rates, "{:.1f}") + text(difference, " ({:+.1f})", "")
        table.loc["Real"] = text(rates.loc["Real"], "{:.1f}")
        show(f"{title} (difference from the real data)", table)

    percentages(f"1. % of the patients in every {group}", *group_shares(datasets, spec), "groups.csv")
    rates, n = relapse(datasets, spec)
    percentages(f"2. {label}: % of the patients by {group}", rates, n, "relapse.csv")

    curves, table = cumulative_incidence(datasets, spec, seed)
    curves.to_csv(out / "cumulative_incidence.csv", index=False)
    show(f"3. {label}: cumulative incidence (%) by {group} (95% CI of the real data)", table)

    ratios = fine_gray_model(datasets, spec, seed)
    ratios.to_csv(out / "fine_gray.csv")
    cells = ratios.apply(lambda r: "-" if np.isnan(r["HR"]) else "{HR:.2f} ({Low:.2f}-{High:.2f}) ".format(**r)
                         + ("p<0.001" if r["p"] < 0.001 else f"p={r['p']:.3f}"), axis=1)
    show(f"4. {label}: multivariate Fine-Gray model, hazard ratio (95% CI) and p-value",
         cells.unstack().reindex(index=list(datasets), columns=ratios.index.unique("Term")))

    distance, scaled = radar(datasets, schema, cfg, rates, ratios)
    pd.concat({"distance": distance, "scaled": scaled}, names=["Value", "Generator"]).to_csv(out / "radar.csv")
    show("5. Radar: distance from the real data, for the attacks from random guessing (scaled: 1 smallest, 0 largest)",
         (distance.map("{:.4f}".format) + scaled.map(" ({:.2f})".format)).T)
    print(f"\nValues of the five tables, with all their digits, in {out}", flush=True)


if __name__ == "__main__":
    import warnings

    import main

    warnings.filterwarnings("ignore")
    config = main.load_config()
    real_, schema_ = data.load(config)
    run(config, real_, schema_)
