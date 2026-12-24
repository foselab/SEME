"""METABRIC figures of the paper (main.py --plot), saved as PNG and PDF in plots/. Nothing is computed here: every
figure is drawn from the values that the previous steps saved in runs/.

1. group_difference: synthetic - real percentage of the patients in every NPI group, against the 95% interval of the
   difference expected from sampling alone (clinical/groups.csv);
2. relapse_difference: the same for the percentage of the patients with relapse in every NPI group
   (clinical/relapse.csv);
3. cumulative_incidence_<group>: cumulative incidence of relapse, one figure per NPI group with the same axes, the real
   data with its 95% CI (clinical/cumulative_incidence.csv);
4. fine_gray: hazard ratios of the tumour grade in the multivariate Fine-Gray model of relapse, the 95% CI of the real
   data as a gray band, filled markers for p < 0.05 (clinical/fine_gray.csv);
5. radar: distance of every generator from the real data on ten indicators, scaled over the generators from 0 (largest
   distance, centre) to 1 (smallest, outer circle) (clinical/radar.csv);
6. security_auc: AUC-ROC of the four membership inference attacks over the security splits, every generator and the
   MixUp reference (security.csv).

Each figure shows every generator; all but the radar also come with only one generator of PAIRED against the real data
(against MixUp in 6), name suffix _<generator>.

    python -m src.plots    # this step only, from the values already in runs/
"""
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib import ticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from .clinical import HR_RANGE  # noqa: E402
from .security import ATTACKS  # noqa: E402

sns.set_theme(style="whitegrid")
PAIRED = ("TVAE",)
COLORS = {"Real": "#111111", "TVAE": "#0173b2", "TabSyn": "#de8f05", "CTGAN": "#029e73", "CopulaGAN": "#882255",
          "GaussianCopula": "#cc78bc", "MixUp": "#898781"}
MARKERS = {"Real": "o", "TVAE": "o", "TabSyn": "s", "CTGAN": "^", "CopulaGAN": "D", "GaussianCopula": "v"}
INK, BAND = "#52514e", "#e1e0d9"   # secondary text, gray bands


# --------------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------------
def save(fig, cfg, name):
    cfg["plots"].mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(cfg["plots"] / f"{name}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def legend_below(fig, handles, ncol):
    fig.legend(handles=handles, loc="outside lower center", ncol=ncol, frameon=False, fontsize=9)


def versions(datasets):
    """(generators, suffix of the file name, name in the legend) of every version of a figure: all the generators,
    then each one of PAIRED alone, as Synthetic against Original."""
    names = [n for n in COLORS if n in set(datasets) - {"Real", "MixUp"}]
    yield names, "", {n: n for n in ["Real", *names]}
    for g in (g for g in PAIRED if g in names):
        yield [g], f"_{g}", {"Real": "Original", g: "Synthetic"}


# --------------------------------------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------------------------------------
def percentage_difference(ax, table, names, decimals, xlabel):
    """Synthetic - real percentage in every group, one bar per generator of `names` with its value; gray band = 95%
    interval of the difference expected from sampling alone, given the numbers of patients of `table`. Returns the
    handles of the legend."""
    levels = [c.removesuffix(" %") for c in table if c.endswith(" %")]
    n = table[[f"{g} n" for g in levels]].clip(lower=1).set_axis(levels, axis=1)
    delta = table[[f"{g} difference" for g in levels]].set_axis(levels, axis=1)
    p = table.loc["Real", [f"{g} %" for g in levels]].set_axis(levels) / 100
    noise = 100 * 1.96 * np.sqrt(p * (1 - p) * (1 / n.loc["Real"] + 1 / n.loc[names].mean()))
    reach = max(noise.max(), delta.loc[names].abs().max().max())
    x, w = np.arange(len(levels)), min(0.76 / len(names), 0.4)
    ax.bar(x, 2 * noise, 0.84, bottom=-noise, color=BAND, zorder=1)
    for i, name in enumerate(names):
        at = x + (i - (len(names) - 1) / 2) * w
        ax.bar(at, delta.loc[name], w, color=COLORS[name], edgecolor="white", linewidth=0.6, zorder=2)
        for xi, v in zip(at, delta.loc[name]):
            if np.isfinite(v):
                text = f"{v:+.{decimals}f}" if round(v, decimals) else f"{0:.{decimals}f}"
                ax.annotate(text.replace("-", "−"), (xi, v), xytext=(0, 2 if v >= 0 else -2),
                            textcoords="offset points", ha="center", va="bottom" if v >= 0 else "top", fontsize=7,
                            color=INK, zorder=4)
    ax.axhline(0, color=INK, lw=0.9, zorder=3)
    ax.set_xticks(x, levels)
    ax.set(xlim=(-0.6, len(x) - 0.4), ylim=(-1.25 * reach, 1.25 * reach), xlabel=xlabel,
           ylabel="% patient difference")
    ax.grid(axis="x", visible=False)
    return [*(Patch(color=COLORS[g], label=g) for g in names), Patch(color=BAND, label="Sampling noise (95%)")]


def group_difference(path, cfg):
    group, table = cfg["clinical"]["group"], pd.read_csv(path, index_col="Dataset")
    for names, suffix, _ in versions(table.index):
        fig, ax = plt.subplots(figsize=(1.9 * len(group["levels"]) + 3, 4.8), layout="constrained")
        handles = percentage_difference(ax, table, names, 2, group["name"])
        fig.suptitle(names[0] if suffix else "All generators", fontsize=14, weight="bold")
        legend_below(fig, handles, len(handles))
        save(fig, cfg, f"group_difference{suffix}")


def relapse_difference(path, cfg):
    group, table = cfg["clinical"]["group"], pd.read_csv(path, index_col="Dataset")
    for names, suffix, _ in versions(table.index):
        fig, ax = plt.subplots(figsize=(1.9 * len(group["levels"]) + 1.6, 4.8), layout="constrained")
        handles = percentage_difference(ax, table, names, 1, group["name"])
        ax.set_title(cfg["clinical"]["endpoint"]["label"], fontsize=12, weight="bold")
        legend_below(fig, handles, 3)
        save(fig, cfg, f"relapse_difference{suffix}")


def cumulative_incidence(path, cfg):
    table = pd.read_csv(path, dtype={"Group": str})
    curves = {key: d for key, d in table.groupby(["Group", "Dataset"])}
    xmax = table.loc[table["Dataset"] == "Real", "Years"].max()
    for names, suffix, label in versions(table["Dataset"]):
        shown = table[table["Dataset"].isin(["Real", *names]) & (table["Years"] <= xmax)]
        top = shown[["CIF", "High"]].max().max()
        handles = [Line2D([], [], color=COLORS["Real"], lw=2.4, label=label["Real"]),
                   Patch(color=COLORS["Real"], alpha=0.12, label=f"{label['Real']} 95% CI"),
                   *(Line2D([], [], color=COLORS[n], lw=1.6, label=label[n]) for n in names)]
        for group in table["Group"].unique():
            fig, ax = plt.subplots(figsize=(5.6, 4.8), layout="constrained")
            if (group, "Real") in curves:
                d = curves[group, "Real"]
                ax.fill_between(d["Years"], d["Low"], d["High"], step="post", color=COLORS["Real"], alpha=0.12,
                                linewidth=0, zorder=1)
                ax.step(d["Years"], d["CIF"], where="post", color=COLORS["Real"], lw=2.4, zorder=3)
            for d, n in ((curves[group, n], n) for n in names if (group, n) in curves):
                ax.step(d["Years"], d["CIF"], where="post", color=COLORS[n], lw=1.6, zorder=2)
            ax.set(xlim=(0, xmax), ylim=(0, min(1.0, 1.1 * top) or 1), xlabel="Time (years)",
                   ylabel="Cumulative incidence")
            ax.set_title(group, fontsize=12, weight="bold")
            legend_below(fig, handles, 4)
            save(fig, cfg, f"cumulative_incidence_{re.sub(r'\W+', '_', group).strip('_')}{suffix}")


def fine_gray(path, cfg):
    spec, table = cfg["clinical"], pd.read_csv(path, index_col=["Dataset", "Term"])
    terms, (low, high) = list(table.index.unique("Term")), HR_RANGE
    for generators, suffix, label in versions(table.index.unique("Dataset")):
        names = ["Real", *generators]
        step, reach = min(0.14, 0.8 / len(names)), [1.0]
        fig, ax = plt.subplots(figsize=(9, 1.25 * len(terms) + 2.2), layout="constrained")
        for j, term in enumerate(terms):
            real = table.loc[("Real", term)].clip(low, high)
            if real.notna().all():
                ax.add_patch(Rectangle((real["Low"], j - 0.46), real["High"] - real["Low"], 0.92, color=BAND,
                                       linewidth=0, zorder=0))
            for k, n in enumerate(names):
                hr, lo, hi, p = table.loc[(n, term), ["HR", "Low", "High", "p"]]
                if np.isnan(hr):   # term constant in the data
                    continue
                y, color = j + (k - (len(names) - 1) / 2) * step, COLORS[n]
                style = dict(color=color, mfc=color if p < 0.05 else "white", mew=1.3, zorder=3)
                if low < hr < high:
                    lo, hi = max(lo, low), min(hi, high)
                    reach += [lo, hi]
                    ax.errorbar(hr, y, xerr=[[hr - lo], [hi - hr]], fmt=MARKERS[n], ms=6.5, elinewidth=1.4, capsize=0,
                                **style)
                else:   # degenerate fit: an arrow at the edge
                    reach.append(np.clip(hr, low, high))
                    ax.plot(reach[-1], y, marker=">" if hr > 1 else "<", ms=8, ls="", **style)
        ax.axvline(1, color=INK, lw=0.9, ls="--", zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(max(min(reach) / 1.35, low), min(max(reach) * 1.35, high))
        ax.xaxis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_yticks(range(len(terms)), [t.split(": ", 1)[1] for t in terms], fontsize=10)
        ax.set_ylim(len(terms) - 0.5, -0.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Subdistribution hazard ratio (95% CI)")
        fig.suptitle(f"{spec['multivariate']['shown']} in the multivariate Fine-Gray model of "
                     f"{spec['endpoint']['label'].lower()}", fontsize=13, weight="bold")
        handles = [Line2D([], [], marker=MARKERS[n], color=COLORS[n], ls="-", lw=1.4, ms=6.5, label=label[n])
                   for n in names]
        handles += [Patch(color=BAND, label=f"{label['Real']} 95% CI"),
                    Line2D([], [], marker="o", color=INK, ls="", ms=6.5, label="p < 0.05"),
                    Line2D([], [], marker="o", color=INK, mfc="white", ls="", ms=6.5, label="p ≥ 0.05")]
        legend_below(fig, handles, -(-len(handles) // 2))
        save(fig, cfg, f"fine_gray{suffix}")


def radar(path, cfg):
    scaled = pd.read_csv(path, index_col=["Value", "Generator"]).loc["scaled"]
    angles = np.linspace(0, 2 * np.pi, scaled.shape[1], endpoint=False)
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"projection": "polar"}, layout="constrained")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)   # clockwise from the top
    for g, v in scaled.iterrows():
        closed = np.r_[angles, angles[0]], np.r_[v, v.iloc[0]]
        ax.fill(*closed, color=COLORS[g], alpha=0.06, linewidth=0, zorder=1)
        ax.plot(*closed, color=COLORS[g], lw=1.5, marker="o", ms=3.5, zorder=2, clip_on=False)
    ax.set_xticks(angles, ["\n".join(c.rsplit(" ", 1)) for c in scaled], fontsize=9.5)
    for text, a in zip(ax.get_xticklabels(), angles):   # lines centred, the block outside the circle
        x, y = np.sin(a), np.cos(a)
        text.set(multialignment="center", ha="left" if x > 0.15 else "right" if x < -0.15 else "center",
                 va="bottom" if y > 0.15 else "top" if y < -0.15 else "center")
    ax.tick_params(axis="x", pad=6)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0], ["0.25", "0.50", "0.75", "1.00"], fontsize=7.5, color=INK)
    ax.set_rlabel_position(np.degrees(angles[1]) / 2)   # between the first two axes
    legend_below(fig, [Line2D([], [], color=COLORS[g], marker="o", lw=1.5, ms=3.5, label=g) for g in scaled.index],
                 len(scaled))
    save(fig, cfg, "radar")


def security_auc(path, cfg):
    results = pd.read_csv(path)
    for names, suffix, _ in versions(results["Generator"]):
        order = [*names, "MixUp"]
        fig, axes = plt.subplots(1, len(ATTACKS), figsize=(min(4.5, 1.2 + 0.55 * len(order)) * len(ATTACKS), 4.5),
                                 sharey=True, layout="constrained")
        for ax, attack in zip(axes, ATTACKS):
            sns.boxplot(data=results[results["Generator"].isin(order)], x="Generator", y=attack, order=order,
                        hue="Generator", hue_order=order, palette=COLORS, legend=False, ax=ax)
            ax.axhline(0.5, color="black", linestyle="--", alpha=0.3)
            ax.set(title=attack, xlabel="", ylabel="AUC-ROC")
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
        save(fig, cfg, f"security_auc{suffix}")


def run(cfg):
    """Draws every figure whose values are in runs/ and names the missing ones."""
    clinical, security = cfg["work_dir"] / "clinical", cfg["work_dir"] / "security.csv"
    for draw, path in ((group_difference, clinical / "groups.csv"), (relapse_difference, clinical / "relapse.csv"),
                       (cumulative_incidence, clinical / "cumulative_incidence.csv"),
                       (fine_gray, clinical / "fine_gray.csv"), (radar, clinical / "radar.csv"),
                       (security_auc, security)):
        if path.exists():
            draw(path, cfg)
        else:
            step = "main.py --security" if path == security else "python -m src.clinical"
            print(f"Figure {draw.__name__} not drawn: {path} not found ({step})", flush=True)
    if cfg["plots"].exists():
        print(f"Figures saved in {cfg['plots']}", flush=True)


if __name__ == "__main__":
    import main

    run(main.load_config())
