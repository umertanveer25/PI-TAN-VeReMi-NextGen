import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

df_pred = pd.read_csv(RES / "test_predictions.csv")
df_comp = pd.read_csv(RES / "complexity_latency.csv")
df_pc = pd.read_csv(RES / "per_class_metrics.csv")

present_ids = sorted(np.unique(np.concatenate([df_pred["y_mc_true"].values, df_pred["y_mc_pred"].values])))
id_to_name = dict(zip(df_pc["class_id"], df_pc["class_name"]))
short_names = [id_to_name[i][:12] for i in present_ids]

cm = confusion_matrix(df_pred["y_mc_true"], df_pred["y_mc_pred"], labels=present_ids, normalize="true")

plt.rcParams.update({"font.size": 9, "figure.dpi": 300})
fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

sns.heatmap(cm, cmap="Blues", annot=True, fmt=".2f", annot_kws={"size": 6.5},
            xticklabels=short_names, yticklabels=short_names, ax=axes[0], cbar=True)
axes[0].set_title("(a) Normalized Confusion Matrix on Official Test Set (PI-TAN)", fontweight="bold")
axes[0].set_xlabel("Predicted Class")
axes[0].set_ylabel("True Class")
axes[0].tick_params(axis="x", rotation=45, labelsize=7.5)
axes[0].tick_params(axis="y", rotation=0, labelsize=7.5)

bars = sns.barplot(data=df_comp, x="model", y="b1_mean_ms", hue="model", palette="magma", legend=False, ax=axes[1])
for p in bars.patches:
    h = p.get_height()
    axes[1].annotate(f"{h:.4f} ms", (p.get_x() + p.get_width() / 2.0, h),
                     ha="center", va="bottom", fontsize=8.5, xytext=(0, 3), textcoords="offset points")
axes[1].set_ylim(0, df_comp["b1_mean_ms"].max() * 1.15)
axes[1].set_title("(b) Batch-1 Mean Inference Latency on Tesla T4 (ms)", fontweight="bold")
axes[1].set_ylabel("Mean Latency (ms)")
axes[1].set_xlabel("Model")

plt.tight_layout()
plt.savefig(FIG / "fig5_confusion_and_latency.png", dpi=300)
plt.close()
print("Saved fig5_confusion_and_latency.png")
