import json
from pathlib import Path

src_nb = json.loads(Path(r"C:\Users\umert\.gemini\antigravity\scratch\dr-salam-p1\dr-salam-paper-1-7.ipynb").read_text(encoding="utf-8"))
wb_dir = Path(r"C:\Users\umert\.gemini\antigravity\scratch\dr-salam-p1\kaggle_worker_b")
wb_dir.mkdir(parents=True, exist_ok=True)

# Keep cells 0..4 (Markdown + Cell 0..3) and replace Cell 4..5 with Worker B's focused suite
wb_cells = src_nb["cells"][:5]

worker_b_code = """# ==============================================================================
# WORKER B: M0-M5 Ablations, Sensitivity, E1-E4 Cross-Scenario, Robustness & Latency
# ==============================================================================
import copy, math, time
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

class V2XSeqDataset(Dataset):
    def __init__(self, X, yb, ym, p):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.yb = torch.tensor(yb, dtype=torch.long)
        self.ym = torch.tensor(ym, dtype=torch.long)
        self.p = torch.tensor(p, dtype=torch.float32)
    def __len__(self): return len(self.yb)
    def __getitem__(self, idx): return self.X[idx], self.yb[idx], self.ym[idx], self.p[idx]

def compute_class_weights(y, num_classes):
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    w = len(y) / (num_classes * counts)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)

def eval_metrics_multiclass(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }

def train_pytorch_model(model, tr_loader, va_loader, epochs=25, lr=1e-3, lambda_phys=0.15, use_focal=True, patience=6, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    model.to(DEVICE)
    y_train_vec = tr_loader.dataset.ym.numpy()
    cls_weights = compute_class_weights(y_train_vec, len(CLASS_NAMES))
    criterion = PhysicsInformedDualLoss(alpha=cls_weights, gamma=2.0, lambda_phys=lambda_phys, use_focal=use_focal)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_score, best_state, wait = -1.0, None, 0
    history = []
    t_start = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_cls, tr_phys, n_batches = 0.0, 0.0, 0.0, 0
        for bx, byb, bym, bp in tr_loader:
            bx, bp, by = bx.to(DEVICE), bp.to(DEVICE), bym.to(DEVICE)
            is_ben = (byb == 0).to(DEVICE)
            opt.zero_grad()
            logits, p_pred, _ = model(bx)
            loss, lc, lp = criterion(logits, by, p_pred, bp, is_ben)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += loss.item(); tr_cls += lc.item(); tr_phys += lp.item(); n_batches += 1
        sched.step()
        model.eval()
        va_preds, va_targs = [], []
        with torch.no_grad():
            for bx, _, bym, _ in va_loader:
                out = model(bx.to(DEVICE))[0]
                va_preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                va_targs.extend(bym.numpy())
        va_f1 = f1_score(va_targs, va_preds, average="macro", zero_division=0)
        history.append({"epoch": ep, "train_loss": tr_loss/n_batches, "train_cls": tr_cls/n_batches, "train_phys": tr_phys/n_batches, "val_macro_f1": va_f1})
        if va_f1 > best_score:
            best_score = va_f1; best_state = copy.deepcopy(model.state_dict()); wait = 0
        else:
            wait += 1
            if wait >= patience: break
    if best_state is not None: model.load_state_dict(best_state)
    return model, pd.DataFrame(history), time.time() - t_start

def predict_pytorch(model, loader):
    model.eval()
    probs_all, preds_all = [], []
    with torch.no_grad():
        for bx, _, _, _ in loader:
            logits = model(bx.to(DEVICE))[0]
            probs = F.softmax(logits, dim=1).cpu().numpy()
            probs_all.append(probs); preds_all.append(np.argmax(probs, axis=1))
    return np.vstack(probs_all), np.concatenate(preds_all)

BATCH_SIZE = 256
tr_ds = V2XSeqDataset(X_tr, yb_tr, ym_tr, p_tr)
va_ds = V2XSeqDataset(X_va, yb_va, ym_va, p_va)
te_ds = V2XSeqDataset(X_te, yb_te, ym_te, p_te)
tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
va_loader = DataLoader(va_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)
te_loader = DataLoader(te_ds, batch_size=512, shuffle=False, num_workers=2, pin_memory=True)

# 1. Ablations M0-M5 across 3 seeds
ABL_SEEDS = [42, 101, 202]
abl_rows = []
best_m0_model, best_m0_preds, best_hist = None, None, None
abl_configs = [
    ("M0: Full PI-TAN", dict(use_gru=True, use_mha=True, lambda_phys=0.15, use_focal=True, single_step=False)),
    ("M1: w/o Physics Loss", dict(use_gru=True, use_mha=True, lambda_phys=0.0, use_focal=True, single_step=False)),
    ("M2: w/o Multi-Head Attn", dict(use_gru=True, use_mha=False, lambda_phys=0.15, use_focal=True, single_step=False)),
    ("M3: w/o Bi-GRU", dict(use_gru=False, use_mha=True, lambda_phys=0.15, use_focal=True, single_step=False)),
    ("M4: w/o Focal Loss (CE)", dict(use_gru=True, use_mha=True, lambda_phys=0.15, use_focal=False, single_step=False)),
    ("M5: Single-Message W=1", dict(use_gru=True, use_mha=True, lambda_phys=0.15, use_focal=True, single_step=True)),
]
for vname, cfg in abl_configs:
    for s in ABL_SEEDS:
        if cfg["single_step"]:
            tr_l = DataLoader(V2XSeqDataset(X_tr[:, -1:, :], yb_tr, ym_tr, p_tr), batch_size=BATCH_SIZE, shuffle=True)
            va_l = DataLoader(V2XSeqDataset(X_va[:, -1:, :], yb_va, ym_va, p_va), batch_size=512, shuffle=False)
            te_l = DataLoader(V2XSeqDataset(X_te[:, -1:, :], yb_te, ym_te, p_te), batch_size=512, shuffle=False)
        else:
            tr_l, va_l, te_l = tr_loader, va_loader, te_loader
        m = PITANModel(14, 64, 4, len(CLASS_NAMES), use_gru=cfg["use_gru"], use_mha=cfg["use_mha"])
        m, hist_df, t_s = train_pytorch_model(m, tr_l, va_l, lambda_phys=cfg["lambda_phys"], use_focal=cfg["use_focal"], seed=s)
        _, preds = predict_pytorch(m, te_l)
        mm = eval_metrics_multiclass(ym_te, preds)
        mm.update({"variant": vname, "seed": s, "params": sum(p.numel() for p in m.parameters()), "train_sec": t_s})
        abl_rows.append(mm)
        if vname.startswith("M0") and s == 42:
            best_m0_model, best_m0_preds, best_hist = m, preds, hist_df
            hist_df.to_csv(OUT_DIR / "training_history.csv", index=False)

df_abl = pd.DataFrame(abl_rows)
df_abl.to_csv(OUT_DIR / "ablation_results.csv", index=False)

# 2. Sensitivity (lambda_phys & attention heads)
sens_rows = []
for lam in [0.0, 0.05, 0.10, 0.15, 0.25, 0.50]:
    m, _, _ = train_pytorch_model(PITANModel(14, 64, 4, len(CLASS_NAMES)), tr_loader, va_loader, lambda_phys=lam, seed=42)
    _, preds = predict_pytorch(m, te_loader)
    mm = eval_metrics_multiclass(ym_te, preds); mm.update({"param": "lambda_phys", "value": lam}); sens_rows.append(mm)
for nh in [1, 2, 4, 8]:
    m, _, _ = train_pytorch_model(PITANModel(14, 64, nh, len(CLASS_NAMES)), tr_loader, va_loader, lambda_phys=0.15, seed=42)
    _, preds = predict_pytorch(m, te_loader)
    mm = eval_metrics_multiclass(ym_te, preds); mm.update({"param": "num_heads", "value": nh}); sens_rows.append(mm)
pd.DataFrame(sens_rows).to_csv(OUT_DIR / "sensitivity_results.csv", index=False)

# 3. Cross-Scenario E1-E4 & Robustness
rob_rows = []
for label, mask in [
    ("E1_Urban_Low", (env_te == "urban") & (den_te == "low")),
    ("E2_Urban_High", (env_te == "urban") & (den_te == "high")),
    ("E3_Highway_Low", (env_te == "highway") & (den_te == "low")),
    ("E4_Highway_High", (env_te == "highway") & (den_te == "high")),
]:
    if mask.sum() > 0:
        mm = eval_metrics_multiclass(ym_te[mask], best_m0_preds[mask])
        mm.update({"condition": label, "n_samples": int(mask.sum())}); rob_rows.append(mm)

for sigma in [0.0, 0.05, 0.15, 0.30]:
    rng = np.random.default_rng(42)
    X_noisy = X_te + rng.normal(0, sigma, size=X_te.shape).astype(np.float32)
    n_loader = DataLoader(V2XSeqDataset(X_noisy, yb_te, ym_te, p_te), batch_size=512, shuffle=False)
    _, n_preds = predict_pytorch(best_m0_model, n_loader)
    mm = eval_metrics_multiclass(ym_te, n_preds); mm.update({"condition": f"Noise_sigma_{sigma}", "n_samples": len(ym_te)}); rob_rows.append(mm)
pd.DataFrame(rob_rows).to_csv(OUT_DIR / "robustness_results.csv", index=False)

# 4. Batch-1 Latency & Complexity
comp_rows = []
dummy_b1 = torch.randn(1, 10, 14, device=DEVICE)
for mname, m_obj in [
    ("MLP", BaselineMLP(14, len(CLASS_NAMES)).to(DEVICE)),
    ("BiLSTM", RNNClassifier(14, 64, len(CLASS_NAMES), "LSTM", True, False).to(DEVICE)),
    ("Transformer", TransformerClassifier(14, 128, 4, len(CLASS_NAMES)).to(DEVICE)),
    ("Proposed PI-TAN", best_m0_model.to(DEVICE)),
]:
    m_obj.eval()
    n_params = sum(p.numel() for p in m_obj.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in m_obj.parameters()) / (1024 ** 2)
    with torch.no_grad():
        for _ in range(50): _ = m_obj(dummy_b1)
        if torch.cuda.is_available(): torch.cuda.synchronize()
        lats = []
        for _ in range(300):
            t0 = time.perf_counter(); _ = m_obj(dummy_b1)
            if torch.cuda.is_available(): torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
    comp_rows.append({
        "model": mname, "params": n_params, "size_mb": round(size_mb, 3),
        "b1_mean_ms": round(float(np.mean(lats)), 4), "b1_median_ms": round(float(np.median(lats)), 4),
        "b1_p95_ms": round(float(np.percentile(lats, 95)), 4), "b1_p99_ms": round(float(np.percentile(lats, 99)), 4),
        "throughput_seq_s": round(1000.0 / float(np.mean(lats)), 1)
    })
pd.DataFrame(comp_rows).to_csv(OUT_DIR / "complexity_latency.csv", index=False)

# 5. Figures 3, 4, 5
plt.rcParams.update({"font.size": 10, "figure.dpi": 300})
fig, ax = plt.subplots(figsize=(10, 5))
sns.barplot(data=df_abl, x="variant", y="macro_f1", ax=ax, palette="viridis")
ax.set_title("(a) Controlled Ablation Study (Macro-F1 across 3 Seeds)"); ax.tick_params(axis="x", rotation=20)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig3_ablation_study.png", dpi=300); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.lineplot(data=best_hist, x="epoch", y="train_cls", label="Focal Loss", ax=axes[0])
sns.lineplot(data=best_hist, x="epoch", y="train_phys", label="Physics Loss", ax=axes[0])
axes[0].set_title("(a) Training Loss Components")
sns.lineplot(data=best_hist, x="epoch", y="val_macro_f1", ax=axes[1], color="green")
axes[1].set_title("(b) Validation Macro-F1 Convergence")
plt.tight_layout(); plt.savefig(FIG_DIR / "fig4_training_dynamics.png", dpi=300); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
cm = confusion_matrix(ym_te, best_m0_preds, normalize="true")
sns.heatmap(cm, cmap="Blues", ax=axes[0], cbar=True)
axes[0].set_title("(a) Normalized 16-Class Confusion Matrix (PI-TAN)")
sns.barplot(data=pd.DataFrame(comp_rows), x="model", y="b1_mean_ms", ax=axes[1], palette="magma")
axes[1].set_title("(b) Batch-1 Mean Inference Latency (ms)")
plt.tight_layout(); plt.savefig(FIG_DIR / "fig5_confusion_and_latency.png", dpi=300); plt.close()
print("[WORKER B DONE]")
"""

wb_cells.append({
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [line + "\n" for line in worker_b_code.strip("\n").splitlines()]
})

(wb_dir / "pitan-ablation-suite.ipynb").write_text(json.dumps({
    "cells": wb_cells,
    "metadata": src_nb["metadata"],
    "nbformat": 4,
    "nbformat_minor": 4
}, indent=2), encoding="utf-8")

(wb_dir / "kernel-metadata.json").write_text(json.dumps({
    "id": "drkfslecturer/pitan-ablation-suite",
    "title": "PI-TAN Ablation & Robustness Suite",
    "code_file": "pitan-ablation-suite.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "keywords": [],
    "dataset_sources": [],
    "kernel_sources": [],
    "competition_sources": [],
    "model_sources": [],
    "machine_shape": "NvidiaTeslaT4"
}, indent=2), encoding="utf-8")

print("Worker B created in:", wb_dir)
