# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:light
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: python_apptainer
#     language: python
#     name: python_apptainer
# ---

# # Metrics with SMI-τ on the main benchmark
# SMI values below a cutoff τ are set to zero before LMS, MSAS, and MSGS, so proxies without any factor of SMI ≥ τ remain unmatched.
# Input: per-run metrics of `evaluation/metric_result_plotting.py` (setting `hvg`, K = 32 / 64 / 256 per dataset).
# Output: Supplementary Fig. 20 and summary numbers.

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats

# +
base = "../../plots/evaluationv2"
out_dir = f"{base}/lms_matched_unmatched"
os.makedirs(out_dir, exist_ok=True)

TAU = 0.5  # default cutoff
taus = [0.0] + [round(0.1 * i, 1) for i in range(1, 10)]
datasets = ["CRISPR screen", "Daniocell", "Developmental pancreas", "Human lung cell atlas", "Immune", "PBMC"]  # order of Fig. 6
KS = {"CRISPR screen": 256, "Daniocell": 256, "Developmental pancreas": 32, "Human lung cell atlas": 64, "Immune": 32, "PBMC": 64}
models = ["DRVI", "DRVI-AP", "scETM", "LIGER", "MOFA", "ICA", "PCA", "scVI", "scVI-ICA", "scVI-PCA", "B-TCVAE", "MICHIGAN"]  # order of Fig. 6
COLORS = {"DRVI": "#1f78b4", "DRVI-AP": "#a6cee3", "scVI": "#e31a1c", "scVI-PCA": "#ff7f00", "scVI-ICA": "#fb9a99", "B-TCVAE": "#bb4430",
          "MICHIGAN": "#f3dfa2", "scETM": "#845B53", "LIGER": "#791e94", "MOFA": "#d685bd", "ICA": "#519e8a", "PCA": "#b2df8a"}  # as in Fig. 6
plt.rcParams.update({"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5})

runs = pd.read_csv(f"{base}/hvg/all_metrics_raw.csv")  # one row per run (dataset, method, seed)
runs["Dataset"] = runs["Dataset"].str.replace("\n", " ")
runs = runs[runs.Model.isin(models)]
col = lambda metric, t: metric if t == 0 else f"{metric}-t{t}"  # column name of a metric at cutoff t
# -

# ## Metrics with SMI-τ as a function of the cutoff

# +
def draw_curves(ax, ds, values, xs):
    """One line per method: mean over seeds of `values(runs of the method, t)` against the cutoff, with individual seeds as dots."""
    for m in models:
        r = runs[(runs.Dataset == ds) & (runs.Model == m)]
        if r.empty:
            continue
        v = np.array([values(r, t) for t in xs])  # cutoffs x seeds
        c, lw = COLORS[m], (1.8 if m == "DRVI" else 0.9)
        ax.plot(xs, v.mean(axis=1), color=c, lw=lw, marker="o", ms=2.5 if m == "DRVI" else 1.8, zorder=3 if m == "DRVI" else 2, label=m)
        ax.scatter(np.repeat(xs, v.shape[1]), v.ravel(), s=4, color=c, alpha=0.3, lw=0, zorder=1)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)


def draw_metric_vs_cutoff(axes, metric):
    for ax, ds in zip(axes, datasets):
        draw_curves(ax, ds, lambda r, t: r[col(metric, t)].values, taus)
        ax.set_title(f"{ds}\n(K = {KS[ds]})")
        ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_ylim(bottom=0)
        if ds == "Daniocell":
            ax.text(0.97, 0.95, "scETM: n/a", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color="gray")


def add_legend(fig, ax, ncol, bottom):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, bottom, 1, 1))


def save(fig, name):
    fig.savefig(f"{out_dir}/{name}.pdf"); fig.savefig(f"{out_dir}/{name}.png", dpi=200)
    plt.show()


# Supplementary Fig. 20: LMS-SMI-τ (a), MSAS-SMI-τ (b), and MSGS-SMI-τ (c), one column per dataset
metrics = ["LMS-SMI", "MSAS-SMI", "MSGS-SMI"]
fig, axes = plt.subplots(3, 6, figsize=(10.5, 6.6))
for i, (metric, letter) in enumerate(zip(metrics, "abc")):
    draw_metric_vs_cutoff(axes[i], metric)
    axes[i, 0].set_ylabel(f"{metric}-τ")
    axes[i, 0].text(-0.45, 1.05, letter, transform=axes[i, 0].transAxes, fontsize=12, fontweight="bold", va="bottom")
    for ax in axes[i]:
        if i > 0:
            ax.set_title("")
        if i == 2:
            ax.set_xlabel("cutoff τ")
add_legend(fig, axes[0, 0], ncol=12, bottom=0.04)
save(fig, "smi_tau_metrics_vs_cutoff_final_K")

# Panels a and b of Supplementary Fig. 20 as 2 x 3 grids
for metric, name in [("LMS-SMI", "lms"), ("MSAS-SMI", "msas")]:
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.2))
    draw_metric_vs_cutoff(axes.ravel(), metric)
    for ax in axes[1]:
        ax.set_xlabel("cutoff τ")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"{metric}-τ")
    add_legend(fig, axes[0, 0], ncol=7, bottom=0.08)
    save(fig, f"{name}_vs_cutoff_final_K")
# -

# ## Matched proxies
# A proxy is matched at cutoff τ when the optimal matching of LMS-SMI-τ assigns it a factor with SMI ≥ τ.

# +
pct = lambda count: (lambda r, t: 100 * r[f"{count}-SMI-t{t}"].values / r["n_proxies"].values)
fig = plt.figure(figsize=(7.2, 12.0), layout="constrained")
sf_a, sf_b = fig.subfigures(2, 1, height_ratios=[5.6, 6.4])

# a: percentage of matched proxies versus the cutoff
axes = sf_a.subplots(2, 3)
for ax, ds in zip(axes.ravel(), datasets):
    draw_curves(ax, ds, pct("n_matched"), taus[1:])
    ax.axvline(TAU, color="k", lw=0.5, ls=":")
    ax.set_title(f"{ds}\n{int(runs[runs.Dataset == ds].n_proxies.iloc[0])} proxies, K = {KS[ds]}")
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9]); ax.set_ylim(0, 100)
    if ds == "Daniocell":
        ax.text(0.97, 0.95, "scETM: n/a", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color="gray")
for ax in axes[1]:
    ax.set_xlabel("cutoff τ")
for ax in axes[:, 0]:
    ax.set_ylabel("matched proxies (%)")
h, l = axes[0, 0].get_legend_handles_labels()
sf_a.legend(h, l, loc="outside lower center", ncol=7, frameon=False, fontsize=7)

# b: matched (blue) and unmatched (gray) proxies at TAU; numbers are means over seeds (bold: most matched, ties included), dots are seeds
BLUE, GREY = "#1f4e9c", "#e3e3e3"
axes = sf_b.subplots(2, 3, sharey=True)
for ax, ds in zip(axes.ravel(), datasets):
    r = runs[runs.Dataset == ds]
    npx = int(r.n_proxies.iloc[0])
    mean = r.groupby("Model")[f"n_matched-SMI-t{TAU}"].mean()
    for y, m in zip(np.arange(len(models))[::-1], models):
        if m not in mean.index:
            ax.text(0.02, y, "n/a", va="center", fontsize=6.5, color="gray")
            continue
        ax.barh(y, mean[m] / npx, color=BLUE, height=0.72)
        ax.barh(y, 1 - mean[m] / npx, left=mean[m] / npx, color=GREY, height=0.72)
        seeds = r[r.Model == m][f"n_matched-SMI-t{TAU}"] / npx
        ax.scatter(seeds, np.full(len(seeds), y), s=6, color="k", alpha=0.5, lw=0, zorder=3)
        best = round(mean[m], 1) == round(mean.max(), 1)
        ax.text(1.02, y, f"{mean[m]:.1f}", va="center", ha="left", fontsize=6, fontweight="bold" if best else None)
    ax.set_yticks(np.arange(len(models))[::-1]); ax.set_yticklabels(models)
    for lab in ax.get_yticklabels():
        if lab.get_text() == "DRVI":
            lab.set_fontweight("bold")
    ax.set_xlim(0, 1.22); ax.set_xticks([0, 0.5, 1])
    ax.set_title(f"{ds}\n{npx} proxies, K = {KS[ds]}")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
for ax in axes[1]:
    ax.set_xlabel(f"fraction of proxies (τ = {TAU})")
sf_b.legend(handles=[Patch(color=BLUE, label="matched"), Patch(color=GREY, label="unmatched")], loc="outside lower center", ncol=2, frameon=False, fontsize=7)
for sf, letter in ((sf_a, "a"), (sf_b, "b")):
    sf.text(0.0, 1.0, letter, fontsize=14, fontweight="bold", ha="left", va="top")
save(fig, f"matched_proxies_merged_tau{TAU}")
# -

# ## CRISPR screen: proxies matched one-to-one (LMS) versus covered by any factor (MSAS)
# A proxy is covered at cutoff τ when at least one factor has SMI ≥ τ with it, so one factor can cover several proxies.

ds = "CRISPR screen"
npx = int(runs[runs.Dataset == ds].n_proxies.iloc[0])
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
for ax, count, title, ylabel, letter in zip(axes, ["n_matched", "n_covered"], ["LMS-SMI-τ: proxies matched one-to-one", "MSAS-SMI-τ: proxies covered by any factor"],
                                            ["matched proxies (%)", "covered proxies (%)"], "ab"):
    draw_curves(ax, ds, pct(count), taus[1:])
    ax.set_title(f"{title}\n{ds} ({npx} proxies, K = {KS[ds]})")
    ax.set_xticks([0.1, 0.3, 0.5, 0.7, 0.9]); ax.set_ylim(0, 100)
    ax.set_xlabel("cutoff τ"); ax.set_ylabel(ylabel); ax.yaxis.set_tick_params(labelleft=True)
    ax.text(-0.18, 1.12, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="bottom")
add_legend(fig, axes[0], ncol=7, bottom=0.1)
save(fig, "crispr_matched_vs_covered_final_K")

# ## Summary numbers

# +
mean = runs.groupby(["Dataset", "Model"]).mean(numeric_only=True)

# LMS-SMI-0.5 averaged over the six datasets, and whether DRVI is highest on every dataset
lms05 = mean[f"LMS-SMI-t{TAU}"].unstack("Model")
print("LMS-SMI-0.5, mean over datasets:", lms05.mean().sort_values(ascending=False).round(2).head(4).to_dict())
print("DRVI highest LMS-SMI-0.5 on all datasets:", bool((lms05.drop(columns="DRVI").max(axis=1) < lms05["DRVI"]).all()))

# cutoffs at which another method has a higher mean LMS-SMI-τ than DRVI (two-sided t-test over seeds)
for ds in datasets:
    for t in taus:
        mu = mean.loc[ds, col("LMS-SMI", t)]
        other = mu.drop("DRVI").idxmax()
        if mu[other] > mu["DRVI"]:
            r = runs[runs.Dataset == ds]
            p = stats.ttest_ind(r[r.Model == "DRVI"][col("LMS-SMI", t)], r[r.Model == other][col("LMS-SMI", t)]).pvalue
            print(f"{ds:24s} τ = {t}: {other} {mu[other]:.3f} vs DRVI {mu['DRVI']:.3f} (p = {p:.3g})")

# combinations of dataset and τ ≥ 0.3 in which DRVI matches the most proxies (ties count)
hi = [(ds, t) for ds in datasets for t in taus if t >= 0.3]
n_best = sum(mean.loc[ds, f"n_matched-SMI-t{t}"]["DRVI"] >= mean.loc[ds, f"n_matched-SMI-t{t}"].max() - 1e-9 for ds, t in hi)
print(f"DRVI matches the most proxies in {n_best} of {len(hi)} combinations of dataset and τ ≥ 0.3")

# CRISPR screen: MSAS-SMI versus LMS-SMI, and proxies covered versus matched at τ = 0.3 (DRVI)
d = mean.loc["CRISPR screen", "DRVI"]
print(f"CRISPR screen, DRVI: MSAS-SMI {d['MSAS-SMI']:.2f}, LMS-SMI {d['LMS-SMI']:.2f}; at τ = 0.3: {d['n_covered-SMI-t0.3']:.0f} of {d['n_proxies']:.0f} proxies covered, "
      f"by {d['n_covering_dims-SMI-t0.3']:.0f} distinct factors, {d['n_matched-SMI-t0.3']:.0f} matched")
