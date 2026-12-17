import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

df_mc = pd.read_csv(RES / "multiclass_metrics.csv")
df_bin = pd.read_csv(RES / "binary_metrics.csv")

pitan_scores = df_mc[df_mc["model"] == "Proposed PI-TAN"].sort_values("seed")["macro_f1"].values
other_models = [m for m in df_mc["model"].unique() if m != "Proposed PI-TAN"]

pvals_raw, tmp_stats = [], []
for om in other_models:
    om_scores = df_mc[df_mc["model"] == om].sort_values("seed")["macro_f1"].values
    diff = pitan_scores - om_scores
    t_stat, t_p = stats.ttest_rel(pitan_scores, om_scores)
    try:
        _, w_p = stats.wilcoxon(pitan_scores, om_scores)
    except Exception:
        w_p = 1.0
    cohen_d = np.mean(diff) / (np.std(diff, ddof=1) + 1e-12)
    tmp_stats.append((om, float(np.mean(diff)), float(t_stat), float(t_p), float(w_p), float(cohen_d)))
    pvals_raw.append(t_p)

order = np.argsort(pvals_raw)
holm_adj = np.ones(len(pvals_raw))
for rank, idx in enumerate(order):
    holm_adj[idx] = min(1.0, pvals_raw[idx] * (len(pvals_raw) - rank))

stat_rows = [
    {
        "contrast": f"PI-TAN vs {om}",
        "mean_macro_f1_diff": md,
        "paired_t_stat": ts,
        "paired_t_p": tp,
        "holm_adj_p": float(holm_adj[idx]),
        "wilcoxon_p": wp,
        "cohens_d": cd,
        "significant_holm_05": bool(holm_adj[idx] < 0.05),
    }
    for idx, (om, md, ts, tp, wp, cd) in enumerate(tmp_stats)
]
pd.DataFrame(stat_rows).to_csv(RES / "statistical_tests.csv", index=False)

plt.rcParams.update({"font.size": 10, "figure.dpi": 300})
fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
sns.boxplot(data=df_mc, x="model", y="macro_f1", hue="model", palette="Blues_r", legend=False, ax=axes[0])
axes[0].set_title("(a) 16-Class Macro-F1 Distribution (3 Seeds)")
axes[0].set_ylabel("Macro-F1")
axes[0].tick_params(axis="x", rotation=35)
sns.barplot(data=df_bin, x="model", y="f1", hue="model", palette="viridis", legend=False, ax=axes[1])
axes[1].set_title("(b) Binary Misbehavior Detection F1-Score")
axes[1].set_ylabel("Binary F1-Score")
axes[1].tick_params(axis="x", rotation=35)
plt.tight_layout()
plt.savefig(FIG / "fig2_benchmark_comparison.png", dpi=300)
plt.close()
print("Saved statistical_tests.csv and fig2_benchmark_comparison.png")
