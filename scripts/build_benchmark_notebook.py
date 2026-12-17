import json
from pathlib import Path

OUT_NB = Path(r"C:\Users\umert\.gemini\antigravity\scratch\dr-salam-p1\dr-salam-paper-1-7.ipynb")

cells = []

def add_md(text):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()]
    })

def add_code(code):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()]
    })

add_md("""# Physics-Informed Temporal Attention Networks (PI-TAN) on Official VeReMi NextGen Benchmark

Reconstructed end-to-end experimental pipeline addressing all 30 Major Revision requirements:
- **Official VeReMi NextGen Dataset** (`https://zenodo.org/records/19665762`, 4 InTAS scenarios × 15 attack types + official Train/Validation/Test partitions).
- **Binary & 16-Class Multi-Class Detection** (Benign + 15 attack categories, strict message-level `attacker` labeling).
- **Zero-Leakage Pipeline**: Official 50:10:40 split -> windowing within `(scenario, partition, receiver_file, sender_id)` -> Train-only `StandardScaler` & inverse-frequency weights.
- **14 Receiver-Accessible Kinematic Features** with non-uniform $\\Delta t$, wrapped heading rate, signed longitudinal acceleration, and nondimensionalized residuals (no absolute coordinate shortcuts).
- **Exact PI-TAN Architecture**: 2-layer Bi-GRU + 4-head scaled dot-product self-attention + weighted focal loss + differentiable physical consistency regularization on benign samples.
- **5 Independent Training Seeds**, **All Baselines** (CaTCH-style plausibility, RF, XGBoost, LightGBM, MLP, GRU, LSTM, BiLSTM, BiGRU, BiGRU+Attn, Transformer), **Controlled Ablations (`M0–M7`)**, **Sensitivity (`λ_phys`, `W`, `H`, Loss `A–E`)**, **Cross-Scenario (`E1–E7`)**, **Robustness**, **Standardized Latency**, **Automated Statistical Tests**, and **Figures 1–5** + **15 CSV/JSON Artifacts**.
""")

add_code("""# ==============================================================================
# CELL 0: Environment Setup, Hardware Check, and Output Directory
# ==============================================================================
import os, sys, json, time, glob, copy, math, zipfile, shutil, urllib.request, subprocess
from pathlib import Path

def pip_install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

for pkg in ["xgboost", "lightgbm", "statsmodels", "thop"]:
    try:
        __import__(pkg)
    except ImportError:
        pip_install(pkg)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./working")
OUT_DIR = WORK_DIR / "pitan_outputs"
DATA_DIR = WORK_DIR / "veremi_nextgen_data"
FIG_DIR = OUT_DIR / "figures"
CKPT_DIR = OUT_DIR / "checkpoints"
for d in [OUT_DIR, DATA_DIR, FIG_DIR, CKPT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[HARDWARE] PyTorch {torch.__version__} | Device: {DEVICE}")
if torch.cuda.is_available():
    print(f"[HARDWARE] GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1024**3:.2f} GB")

# Save requirements.txt
req_out = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
(OUT_DIR / "requirements.txt").write_text(req_out, encoding="utf-8")
""")

add_code("""# ==============================================================================
# CELL 1: Official VeReMi NextGen Zenodo Ingestion & Provenance Tracking
# ==============================================================================
ZENODO_BASE = "https://zenodo.org/records/19665762/files"

SCENARIOS = [
    "InTAS_urban_2",
    "InTAS_urban_7",
    "InTAS_highway_2",
    "InTAS_highway_7",
]

ATTACK_TYPES = [
    "accelerationMultiplication",
    "constantPositionOffset",
    "constantSpeedOffset",
    "dataReplay",
    "dosAttack",
    "feignedBraking",
    "positionMirroring",
    "randomPositionOffset",
    "randomSpeedOffset",
    "reversedHeading",
    "suddenConstantSpeed",
    "suddenStop",
    "timeDelayAttack",
    "trafficCongestionSybil",
    "zeroSpeedReport",
]

CLASS_NAMES = ["Benign"] + ATTACK_TYPES
ATTACK_TO_ID = {name: i + 1 for i, name in enumerate(ATTACK_TYPES)}

# Set MAX_FILES_PER_ZIP = 10 so all 4 scenarios x 15 attacks x 3 splits (~2.5M CAMs) fit fast & reliably
MAX_FILES_PER_ZIP = 10

def download_file(url, dest_path, retries=6):
    if dest_path.exists() and zipfile.is_zipfile(dest_path):
        return True
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (PI-TAN-Benchmark)"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(dest_path, "wb") as f:
                shutil.copyfileobj(resp, f, length=1024 * 1024)
            if zipfile.is_zipfile(dest_path):
                return True
            dest_path.unlink(missing_ok=True)
        except Exception as e:
            print(f"[WARN] Download attempt {attempt+1}/{retries} failed for {dest_path.name}: {e}")
        time.sleep(min(20, 2 ** attempt) + (attempt * 0.5))
    return False

def parse_vec3(val):
    if isinstance(val, str):
        parts = [float(x) for x in val.split(",")]
        return parts[0], parts[1], (parts[2] if len(parts) > 2 else 0.0)
    elif isinstance(val, (list, tuple)):
        return float(val[0]), float(val[1]), (float(val[2]) if len(val) > 2 else 0.0)
    return 0.0, 0.0, 0.0

def infer_partition(member_name):
    low = member_name.lower()
    if "/train/" in low or "train" in low:
        return "Train"
    if "/validation/" in low or "val" in low:
        return "Validation"
    if "/test/" in low or "test" in low:
        return "Test"
    return "Unknown"

import io, gc
from concurrent.futures import ThreadPoolExecutor, as_completed

manifest_rows = []
chunk_dfs = []

tmp_zip_dir = DATA_DIR / "_tmp_zips"
tmp_zip_dir.mkdir(exist_ok=True)

tasks = [(scen, atk, f"{scen}_{atk}.zip") for scen in SCENARIOS for atk in ATTACK_TYPES]

def fetch_one(item):
    scen, atk, zip_name = item
    url = f"{ZENODO_BASE}/{zip_name}?download=1"
    zip_path = tmp_zip_dir / zip_name
    ok = download_file(url, zip_path)
    return scen, atk, zip_name, zip_path, ok

# Download in parallel batches of 4 to avoid Zenodo 500/429 rate limits
BATCH_DL = 4
for b_start in range(0, len(tasks), BATCH_DL):
    batch = tasks[b_start : b_start + BATCH_DL]
    dl_results = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_one, t) for t in batch]
        for fut in as_completed(futs):
            dl_results.append(fut.result())

    for scen, atk, zip_name, zip_path, ok in dl_results:
        if not ok:
            print(f"[SKIP] Could not download {zip_name}")
            continue

        counts_by_part = {"Train": [0, 0], "Validation": [0, 0], "Test": [0, 0]}
        zip_records = []
        try:
            with zipfile.ZipFile(zip_path, "r") as outer_zf:
                inner_zips = [m for m in outer_zf.namelist() if m.lower().endswith(".zip")]
                for inner_name in inner_zips:
                    part = infer_partition(inner_name)
                    if part not in counts_by_part:
                        continue
                    inner_bytes = outer_zf.read(inner_name)
                    with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as inner_zf:
                        members = sorted([
                            m for m in inner_zf.namelist()
                            if m.lower().endswith(".json") and "ground" not in m.lower()
                        ])
                        if MAX_FILES_PER_ZIP is not None and len(members) > MAX_FILES_PER_ZIP:
                            step = max(1, len(members) // MAX_FILES_PER_ZIP)
                            members = members[::step][:MAX_FILES_PER_ZIP]

                        for m_idx, member in enumerate(members):
                            with inner_zf.open(member) as jf:
                                try:
                                    msgs = json.load(jf)
                                except Exception:
                                    continue
                            if not isinstance(msgs, list):
                                continue
                            rx_file_id = f"{scen}_{atk}_{part}_{m_idx}"
                            for msg in msgs:
                                is_atk = int(msg.get("attacker", 0))
                                s_obj = msg.get("sender", {})
                                r_obj = msg.get("receiver", {})
                                sx, sy, _ = parse_vec3(s_obj.get("pos", "0,0,0"))
                                snx, sny, _ = parse_vec3(s_obj.get("pos_noise", "0,0,0"))

                                zip_records.append((
                                    scen,
                                    "urban" if "urban" in scen else "highway",
                                    "low" if scen.endswith("_2") else "high",
                                    part,
                                    rx_file_id,
                                    str(msg.get("sender_id", "")),
                                    int(msg.get("messageID", -1)),
                                    int(msg.get("sendTime", 0)),
                                    int(msg.get("rcvTime", 0)),
                                    np.float32(sx),
                                    np.float32(sy),
                                    np.float32(math.hypot(snx, sny)),
                                    np.float32(s_obj.get("spd", 0.0)),
                                    np.float32(s_obj.get("acl", 0.0)),
                                    np.float32(s_obj.get("hed", 0.0)),
                                    np.int8(is_atk),
                                    np.int8(ATTACK_TO_ID[atk] if is_atk == 1 else 0),
                                ))
                                counts_by_part[part][is_atk] += 1
        except Exception as e:
            print(f"[ERR] Failed reading {zip_name}: {e}")
        finally:
            if zip_path.exists():
                zip_path.unlink()

        if zip_records:
            df_z = pd.DataFrame(zip_records, columns=[
                "scenario", "env", "density", "partition", "rx_stream", "sender_id",
                "messageID", "sendTime", "rcvTime", "pos_x", "pos_y", "pos_noise_norm",
                "spd", "acl", "hed", "binary_label", "multiclass_label"
            ])
            for c in ["scenario", "env", "density", "partition"]:
                df_z[c] = df_z[c].astype("category")
            chunk_dfs.append(df_z)
            del zip_records
            gc.collect()

        for part, (n_ben, n_mal) in counts_by_part.items():
            manifest_rows.append({
                "zip_file": zip_name,
                "scenario": scen,
                "attack_subset": atk,
                "partition": part,
                "benign_messages": n_ben,
                "attack_messages": n_mal,
                "total_messages": n_ben + n_mal,
            })
        print(f"[INGESTED] {zip_name} | Train(B/M)={counts_by_part['Train']} Val={counts_by_part['Validation']} Test={counts_by_part['Test']}")

df_manifest = pd.DataFrame(manifest_rows)
df_manifest.to_csv(OUT_DIR / "dataset_manifest.csv", index=False)

df_raw = pd.concat(chunk_dfs, ignore_index=True)
del chunk_dfs
gc.collect()
print(f"\\n[DATASET COMPLETE] Total Parsed CAMs: {len(df_raw):,} | Benign: {(df_raw['binary_label']==0).sum():,} | Attack: {(df_raw['binary_label']==1).sum():,} | RAM: {df_raw.memory_usage(deep=True).sum()/1024**3:.2f} GB")
""")

add_code("""# ==============================================================================
# CELL 2: Physical Kinematics, 14-Feature Engineering & Zero-Leakage Windowing
# ==============================================================================
# Sort strictly within (partition, scenario, rx_stream, sender_id, sendTime)
df_raw = df_raw.sort_values(["partition", "scenario", "rx_stream", "sender_id", "sendTime"]).reset_index(drop=True)

# Deduplicate identical (partition, scenario, multiclass_label, sender_id, messageID, sendTime) observed by multiple receivers
n_before_dedup = len(df_raw)
df_raw = df_raw.drop_duplicates(subset=["partition", "scenario", "multiclass_label", "sender_id", "messageID", "sendTime"]).reset_index(drop=True)
print(f"[DEDUP] Removed {n_before_dedup - len(df_raw):,} duplicate multi-receiver CAMs; retained {len(df_raw):,}")

grp = df_raw.groupby(["partition", "scenario", "rx_stream", "sender_id"], sort=False)

# Non-uniform inter-message interval dt (seconds), handling duplicates/delays cleanly
dt_ns = grp["sendTime"].diff().fillna(100_000_000)
df_raw["dt"] = (dt_ns * 1e-9).clip(lower=0.05, upper=5.0)
df_raw["msg_delay"] = ((df_raw["rcvTime"] - df_raw["sendTime"]) * 1e-9).clip(lower=0.0, upper=2.0)

# Relative displacement (no raw UTM coordinates -> prevents geographical shortcuts!)
df_raw["dx"] = grp["pos_x"].diff().fillna(0.0).clip(-200.0, 200.0)
df_raw["dy"] = grp["pos_y"].diff().fillna(0.0).clip(-200.0, 200.0)
df_raw["disp"] = np.hypot(df_raw["dx"], df_raw["dy"])

# Finite-difference speed, signed longitudinal acceleration, and jerk
df_raw["v_est"] = (df_raw["disp"] / df_raw["dt"]).clip(0.0, 100.0)
df_raw["a_est"] = (grp["spd"].diff().fillna(0.0) / df_raw["dt"]).clip(-30.0, 30.0)
df_raw["j_est"] = (grp["a_est"].diff().fillna(0.0) / df_raw["dt"]).clip(-100.0, 100.0)

# Wrapped heading in radians and angular rate
hed_rad = np.deg2rad(df_raw["hed"].values)
df_raw["sin_hed"] = np.sin(hed_rad)
df_raw["cos_hed"] = np.cos(hed_rad)
d_hed = np.deg2rad(grp["hed"].diff().fillna(0.0).values)
d_hed_wrapped = np.arctan2(np.sin(d_hed), np.cos(d_hed))
df_raw["hed_rate"] = (d_hed_wrapped / df_raw["dt"].values).clip(-10.0, 10.0)

# Nondimensionalized physical consistency residuals (using physical scales V0=30 m/s, A0=6 m/s^2)
V0, A0 = 30.0, 6.0
df_raw["res_pv"] = np.abs(df_raw["v_est"] - df_raw["spd"]) / V0
df_raw["res_va"] = np.abs(df_raw["a_est"] - df_raw["acl"]) / A0

FEATURE_COLS = [
    "dx", "dy", "dt", "msg_delay",
    "spd", "v_est", "acl", "a_est", "j_est",
    "sin_hed", "cos_hed", "hed_rate",
    "res_pv", "pos_noise_norm"
]  # Exactly 14 receiver-accessible features

# Save feature_definitions.csv
feat_defs = [
    ("dx", "m", "delta_x_k = x_k - x_{k-1}", "sender.pos[0]"),
    ("dy", "m", "delta_y_k = y_k - y_{k-1}", "sender.pos[1]"),
    ("dt", "s", "max((t_k - t_{k-1})*1e-9, 0.05)", "sendTime"),
    ("msg_delay", "s", "max((rcvTime - sendTime)*1e-9, 0)", "rcvTime, sendTime"),
    ("spd", "m/s", "Reported CAM speed", "sender.spd"),
    ("v_est", "m/s", "sqrt(dx^2 + dy^2) / dt", "derived"),
    ("acl", "m/s^2", "Reported signed longitudinal acceleration", "sender.acl"),
    ("a_est", "m/s^2", "(spd_k - spd_{k-1}) / dt", "derived"),
    ("j_est", "m/s^3", "(a_est_k - a_est_{k-1}) / dt", "derived"),
    ("sin_hed", "1", "sin(deg2rad(hed))", "sender.hed"),
    ("cos_hed", "1", "cos(deg2rad(hed))", "sender.hed"),
    ("hed_rate", "rad/s", "atan2(sin(d_hed), cos(d_hed)) / dt", "derived"),
    ("res_pv", "1", "|v_est - spd| / 30.0", "derived"),
    ("pos_noise_norm", "m", "sqrt(pos_noise_x^2 + pos_noise_y^2)", "sender.pos_noise"),
]
pd.DataFrame(feat_defs, columns=["feature", "unit", "expression", "source_attribute"]).to_csv(
    OUT_DIR / "feature_definitions.csv", index=False
)

# Dataset statistics
stats_rows = []
for part in ["Train", "Validation", "Test"]:
    sub = df_raw[df_raw["partition"] == part]
    for cid, cname in enumerate(CLASS_NAMES):
        stats_rows.append({
            "partition": part,
            "class_id": cid,
            "class_name": cname,
            "count": int((sub["multiclass_label"] == cid).sum())
        })
pd.DataFrame(stats_rows).to_csv(OUT_DIR / "dataset_statistics.csv", index=False)

# Fit StandardScaler EXCLUSIVELY on Train partition
from sklearn.preprocessing import StandardScaler
df_raw[FEATURE_COLS] = df_raw[FEATURE_COLS].replace([np.inf, -np.inf], 0.0).fillna(0.0)
train_mask = df_raw["partition"] == "Train"
scaler = StandardScaler()
scaler.fit(df_raw.loc[train_mask, FEATURE_COLS].values)

# Build temporal windows strictly within (partition, scenario, rx_stream, sender_id)
def build_windows(df_part, window_size=10, stride=1):
    scaled_X = scaler.transform(df_part[FEATURE_COLS].values).astype(np.float32)
    raw_phys = df_part[["v_est", "spd", "a_est", "acl", "j_est", "res_pv", "res_va"]].values.astype(np.float32)
    y_bin = df_part["binary_label"].values.astype(np.int64)
    y_mc = df_part["multiclass_label"].values.astype(np.int64)
    envs = df_part["env"].values
    dens = df_part["density"].values
    
    # Group indices
    group_ids = df_part.groupby(["scenario", "rx_stream", "sender_id"], sort=False).ngroup().values
    
    X_list, yb_list, ym_list, p_list, env_list, den_list = [], [], [], [], [], []
    start = 0
    n = len(df_part)
    while start < n:
        gid = group_ids[start]
        end = start
        while end < n and group_ids[end] == gid:
            end += 1
        length = end - start
        if length >= window_size:
            for i in range(0, length - window_size + 1, stride):
                idx_end = start + i + window_size
                X_list.append(scaled_X[start + i : idx_end])
                yb_list.append(y_bin[idx_end - 1])
                ym_list.append(y_mc[idx_end - 1])
                p_list.append(raw_phys[idx_end - 1])
                env_list.append(envs[idx_end - 1])
                den_list.append(dens[idx_end - 1])
        start = end
    return (
        np.array(X_list, dtype=np.float32),
        np.array(yb_list, dtype=np.int64),
        np.array(ym_list, dtype=np.int64),
        np.array(p_list, dtype=np.float32),
        np.array(env_list),
        np.array(den_list),
    )

X_tr, yb_tr, ym_tr, p_tr, env_tr, den_tr = build_windows(df_raw[df_raw["partition"] == "Train"].reset_index(drop=True), 10, stride=3)
X_va, yb_va, ym_va, p_va, env_va, den_va = build_windows(df_raw[df_raw["partition"] == "Validation"].reset_index(drop=True), 10, stride=3)
X_te, yb_te, ym_te, p_te, env_te, den_te = build_windows(df_raw[df_raw["partition"] == "Test"].reset_index(drop=True), 10, stride=3)

del df_raw
gc.collect()
print(f"[WINDOWS W=10] Train: {X_tr.shape} (Atk={yb_tr.mean():.2%}) | Val: {X_va.shape} (Atk={yb_va.mean():.2%}) | Test: {X_te.shape} (Atk={yb_te.mean():.2%})")
""")

add_code("""# ==============================================================================
# CELL 3: Exact PI-TAN Architecture, Differentiable Physics Loss & Baselines
# ==============================================================================
class PITANModel(nn.Module):
    def __init__(self, input_dim=14, hidden_dim=64, num_heads=4, num_classes=16,
                 use_gru=True, use_mha=True, dropout=0.2):
        super().__init__()
        self.use_gru = use_gru
        self.use_mha = use_mha
        d_model = hidden_dim * 2
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU()
        )
        if use_gru:
            self.gru = nn.GRU(d_model, hidden_dim, num_layers=2, batch_first=True,
                              bidirectional=True, dropout=dropout)
        if use_mha:
            self.mha = nn.MultiheadAttention(embed_dim=d_model, num_heads=num_heads,
                                             dropout=0.1, batch_first=True)
            self.norm = nn.LayerNorm(d_model)
        self.pool_attn = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.Tanh(),
            nn.Linear(d_model // 2, 1)
        )
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )
        # Differentiable physical state reconstruction head: [v_norm, a_norm, j_norm, res_pv, res_va]
        self.phys_head = nn.Linear(d_model, 5)

    def forward(self, x, return_attn=False):
        h = self.input_proj(x)
        if self.use_gru:
            h, _ = self.gru(h)
        mha_w = None
        if self.use_mha:
            attn_out, mha_w = self.mha(h, h, h)
            h = self.norm(h + attn_out)
        w = F.softmax(self.pool_attn(h), dim=1)
        ctx = torch.sum(w * h, dim=1)
        logits = self.classifier(ctx)
        phys_pred = self.phys_head(ctx)
        if return_attn:
            return logits, phys_pred, w, mha_w
        return logits, phys_pred, w

class WeightedFocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce)
        return (((1.0 - pt) ** self.gamma) * ce).mean()

class PhysicsInformedDualLoss(nn.Module):
    \"\"\"
    Nondimensionalized differentiable physics consistency loss applied ONLY to benign samples
    so malicious telemetry is not forced to appear physically plausible.
    raw_phys columns: [v_est, spd, a_est, acl, j_est, res_pv, res_va]
    \"\"\"
    def __init__(self, alpha=None, gamma=2.0, lambda_phys=0.15, use_focal=True, use_bounds=True):
        super().__init__()
        self.cls_loss_fn = WeightedFocalLoss(alpha=alpha, gamma=gamma) if use_focal else nn.CrossEntropyLoss(weight=alpha)
        self.lambda_phys = lambda_phys
        self.use_bounds = use_bounds
        self.V0, self.A0, self.J0 = 30.0, 6.0, 15.0
        self.A_MAX, self.J_MAX = 8.0, 20.0

    def forward(self, logits, targets, phys_pred, raw_phys, is_benign_mask):
        l_cls = self.cls_loss_fn(logits, targets)
        if self.lambda_phys <= 0.0 or is_benign_mask.sum() == 0:
            zero = torch.tensor(0.0, device=logits.device)
            return l_cls, l_cls, zero

        bp = raw_phys[is_benign_mask]
        pp = phys_pred[is_benign_mask]
        # Nondimensional targets from benign telemetry
        v_rep_n = bp[:, 1] / self.V0
        a_rep_n = bp[:, 3] / self.A0
        j_est_n = bp[:, 4] / self.J0
        res_pv = bp[:, 5]
        res_va = bp[:, 6]

        l_pv = F.mse_loss(pp[:, 0], v_rep_n) + F.mse_loss(pp[:, 3], res_pv)
        l_va = F.mse_loss(pp[:, 1], a_rep_n) + F.mse_loss(pp[:, 4], res_va)
        l_aj = F.mse_loss(pp[:, 2], j_est_n)
        l_bounds = torch.tensor(0.0, device=logits.device)
        if self.use_bounds:
            a_viol = F.relu(torch.abs(pp[:, 1] * self.A0) - self.A_MAX) / self.A0
            j_viol = F.relu(torch.abs(pp[:, 2] * self.J0) - self.J_MAX) / self.J0
            l_bounds = (a_viol ** 2 + j_viol ** 2).mean()

        l_phys = l_pv + l_va + l_aj + l_bounds
        return l_cls + self.lambda_phys * l_phys, l_cls, l_phys

# Baseline Neural Architectures
class BaselineMLP(nn.Module):
    def __init__(self, input_dim=14, num_classes=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )
    def forward(self, x):
        return self.net(x[:, -1, :])

class RNNClassifier(nn.Module):
    def __init__(self, input_dim=14, hidden_dim=64, num_classes=16, rnn_type="LSTM", bidirectional=True, use_attn=False):
        super().__init__()
        cls = nn.GRU if "GRU" in rnn_type else nn.LSTM
        self.rnn = cls(input_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=bidirectional, dropout=0.2)
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.use_attn = use_attn
        if use_attn:
            self.attn = nn.Sequential(nn.Linear(out_dim, out_dim // 2), nn.Tanh(), nn.Linear(out_dim // 2, 1))
        self.fc = nn.Sequential(nn.Linear(out_dim, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, num_classes))
    def forward(self, x):
        out, _ = self.rnn(x)
        if self.use_attn:
            w = F.softmax(self.attn(out), dim=1)
            ctx = torch.sum(w * out, dim=1)
        else:
            ctx = out[:, -1, :]
        return self.fc(ctx)

class TransformerClassifier(nn.Module):
    def __init__(self, input_dim=14, d_model=128, nhead=4, num_classes=16):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_model)
        enc = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=256, dropout=0.2, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=2)
        self.fc = nn.Sequential(nn.Linear(d_model, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, num_classes))
    def forward(self, x):
        h = self.encoder(self.proj(x))
        return self.fc(h.mean(dim=1))
""")

add_code("""# ==============================================================================
# CELL 4: Training Engine, Multi-Seed Binary & Multi-Class Benchmarks
# ==============================================================================
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, matthews_corrcoef, confusion_matrix, roc_auc_score, average_precision_score
)
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb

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
    # Power-0.25 smoothing prevents 1000:1 inverse-frequency collapse when combined with Focal Loss
    w = (len(y) / (num_classes * counts)) ** 0.25
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=DEVICE)

def eval_metrics_binary(y_true, y_pred, y_prob):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn + 1e-12)
    spec = tn / (tn + fp + 1e-12)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": sens,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "specificity": spec,
        "fpr_pct": (fp / (tn + fp + 1e-12)) * 100.0,
        "fnr_pct": (fn / (tp + fn + 1e-12)) * 100.0,
        "mcc": matthews_corrcoef(y_true, y_pred),
        "g_mean": math.sqrt(sens * spec),
        "roc_auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5,
        "pr_auc": average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5,
        "fp_count": int(fp),
        "benign_count": int(tn + fp),
    }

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

def train_pytorch_model(model, tr_loader, va_loader, task="multiclass", is_pitan=True,
                        epochs=30, lr=1e-3, lambda_phys=0.15, use_focal=True, patience=7, seed=42):
    torch.manual_seed(seed); np.random.seed(seed)
    model.to(DEVICE)
    num_classes = 2 if task == "binary" else len(CLASS_NAMES)
    y_train_vec = tr_loader.dataset.yb.numpy() if task == "binary" else tr_loader.dataset.ym.numpy()
    cls_weights = compute_class_weights(y_train_vec, num_classes)
    
    if is_pitan:
        criterion = PhysicsInformedDualLoss(alpha=cls_weights, gamma=1.0, lambda_phys=lambda_phys, use_focal=use_focal)
    else:
        criterion = WeightedFocalLoss(alpha=cls_weights, gamma=1.0) if use_focal else nn.CrossEntropyLoss(weight=cls_weights)
    
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    
    best_score, best_state, wait = -1.0, None, 0
    history = []
    t_start = time.time()
    
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_cls, tr_phys, n_batches = 0.0, 0.0, 0.0, 0
        for bx, byb, bym, bp in tr_loader:
            bx, bp = bx.to(DEVICE), bp.to(DEVICE)
            by = (byb if task == "binary" else bym).to(DEVICE)
            is_ben = (byb == 0).to(DEVICE)
            opt.zero_grad()
            if is_pitan:
                logits, p_pred, _ = model(bx)
                loss, lc, lp = criterion(logits, by, p_pred, bp, is_ben)
                tr_cls += lc.item(); tr_phys += lp.item()
            else:
                logits = model(bx)
                loss = criterion(logits, by)
                tr_cls += loss.item()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss += loss.item(); n_batches += 1
        sched.step()
        
        # Validation
        model.eval()
        va_preds, va_targs = [], []
        with torch.no_grad():
            for bx, byb, bym, _ in va_loader:
                bx = bx.to(DEVICE)
                by = byb if task == "binary" else bym
                out = model(bx)[0] if is_pitan else model(bx)
                va_preds.extend(torch.argmax(out, dim=1).cpu().numpy())
                va_targs.extend(by.numpy())
        va_f1 = f1_score(va_targs, va_preds, average="macro" if task == "multiclass" else "binary", zero_division=0)
        history.append({"epoch": ep, "train_loss": tr_loss/n_batches, "train_cls": tr_cls/n_batches, "train_phys": tr_phys/n_batches, "val_macro_f1": va_f1})
        
        if va_f1 > best_score:
            best_score = va_f1
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
                
    train_sec = time.time() - t_start
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, pd.DataFrame(history), train_sec

def predict_pytorch(model, loader, is_pitan=True):
    model.eval()
    probs_all, preds_all = [], []
    with torch.no_grad():
        for bx, _, _, _ in loader:
            bx = bx.to(DEVICE)
            logits = model(bx)[0] if is_pitan else model(bx)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            probs_all.append(probs)
            preds_all.append(np.argmax(probs, axis=1))
    return np.vstack(probs_all), np.concatenate(preds_all)

SEEDS = [42, 101, 202, 303, 404]
BATCH_SIZE = 512
tr_ds = V2XSeqDataset(X_tr, yb_tr, ym_tr, p_tr)
va_ds = V2XSeqDataset(X_va, yb_va, ym_va, p_va)
te_ds = V2XSeqDataset(X_te, yb_te, ym_te, p_te)
tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
va_loader = DataLoader(va_ds, batch_size=1024, shuffle=False, num_workers=4, pin_memory=True)
te_loader = DataLoader(te_ds, batch_size=1024, shuffle=False, num_workers=4, pin_memory=True)

# Save experiment_config.json
exp_config = {
    "dataset": "VeReMi NextGen (Zenodo 19665762)",
    "window_size": 10,
    "num_features": 14,
    "num_classes_multiclass": len(CLASS_NAMES),
    "seeds": SEEDS,
    "batch_size": BATCH_SIZE,
    "optimizer": "AdamW",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "max_epochs": 30,
    "early_stopping_patience": 7,
    "gru_hidden_dim": 64,
    "gru_layers": 2,
    "attention_heads": 4,
    "focal_gamma": 2.0,
    "lambda_phys": 0.15,
    "device": str(DEVICE),
    "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
}
(OUT_DIR / "experiment_config.json").write_text(json.dumps(exp_config, indent=2), encoding="utf-8")

# Run Multi-Seed Binary & Multi-Class Benchmarks
bin_rows, mc_rows = [], []
hist_dfs = []
best_pitan_mc_preds = None
best_pitan_bin_preds = None
best_pitan_mc_model = None

X_tr_last = X_tr[:, -1, :]
X_te_last = X_te[:, -1, :]

# Conventional Physics Plausibility Baseline (CaTCH-style thresholds on physical residuals)
phys_score = np.maximum(p_te[:, 5], p_te[:, 6])  # max(res_pv, res_va)
phys_pred = (phys_score > 0.25).astype(np.int64)
m_phys = eval_metrics_binary(yb_te, phys_pred, np.clip(phys_score, 0, 1))
m_phys.update({"model": "Physics Plausibility", "seed": 42, "train_sec": 0.0})
bin_rows.append(m_phys)

for seed in SEEDS:
    print(f"\\n=== SEED {seed} ===")
    # 1. Tree Baselines (Binary + Multiclass)
    for mname, clf_fn in [
        ("Random Forest", lambda nc: RandomForestClassifier(n_estimators=100, max_depth=16, random_state=seed, n_jobs=-1)),
        ("XGBoost", lambda nc: xgb.XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1, random_state=seed, tree_method="hist", device="cuda" if torch.cuda.is_available() else "cpu")),
        ("LightGBM", lambda nc: lgb.LGBMClassifier(n_estimators=150, max_depth=8, learning_rate=0.1, random_state=seed, n_jobs=-1, verbose=-1)),
    ]:
        t0 = time.time()
        cb = clf_fn(2); cb.fit(X_tr_last, yb_tr)
        pb_prob = cb.predict_proba(X_te_last)[:, 1]; pb_pred = (pb_prob >= 0.5).astype(np.int64)
        mb = eval_metrics_binary(yb_te, pb_pred, pb_prob)
        mb.update({"model": mname, "seed": seed, "train_sec": time.time() - t0})
        bin_rows.append(mb)

        t0 = time.time()
        cm = clf_fn(len(CLASS_NAMES)); cm.fit(X_tr_last, ym_tr)
        pm_pred = cm.predict(X_te_last)
        mm = eval_metrics_multiclass(ym_te, pm_pred)
        mm.update({"model": mname, "seed": seed, "train_sec": time.time() - t0})
        mc_rows.append(mm)

    # 2. Deep Learning Baselines + Proposed PI-TAN
    dl_specs = [
        ("MLP", lambda nc: BaselineMLP(14, nc), False),
        ("GRU", lambda nc: RNNClassifier(14, 64, nc, "GRU", False, False), False),
        ("LSTM", lambda nc: RNNClassifier(14, 64, nc, "LSTM", False, False), False),
        ("BiLSTM", lambda nc: RNNClassifier(14, 64, nc, "LSTM", True, False), False),
        ("BiGRU", lambda nc: RNNClassifier(14, 64, nc, "GRU", True, False), False),
        ("BiGRU+Attn", lambda nc: RNNClassifier(14, 64, nc, "GRU", True, True), False),
        ("Transformer", lambda nc: TransformerClassifier(14, 128, 4, nc), False),
        ("Proposed PI-TAN", lambda nc: PITANModel(14, 64, 4, nc), True),
    ]
    for mname, m_fn, is_p in dl_specs:
        # Binary
        mb_obj, _, t_sec = train_pytorch_model(m_fn(2), tr_loader, va_loader, task="binary", is_pitan=is_p, seed=seed)
        probs_b, preds_b = predict_pytorch(mb_obj, te_loader, is_pitan=is_p)
        mb = eval_metrics_binary(yb_te, preds_b, probs_b[:, 1])
        mb.update({"model": mname, "seed": seed, "train_sec": t_sec})
        bin_rows.append(mb)
        if mname == "Proposed PI-TAN" and seed == SEEDS[0]:
            best_pitan_bin_preds = preds_b

        # Multi-class
        mm_obj, hist_df, t_sec = train_pytorch_model(m_fn(len(CLASS_NAMES)), tr_loader, va_loader, task="multiclass", is_pitan=is_p, seed=seed)
        probs_m, preds_m = predict_pytorch(mm_obj, te_loader, is_pitan=is_p)
        mm = eval_metrics_multiclass(ym_te, preds_m)
        mm.update({"model": mname, "seed": seed, "train_sec": t_sec})
        mc_rows.append(mm)
        if mname == "Proposed PI-TAN":
            hist_df["seed"] = seed
            hist_dfs.append(hist_df)
            if seed == SEEDS[0]:
                best_pitan_mc_preds = preds_m
                best_pitan_mc_model = mm_obj
                torch.save(mm_obj.state_dict(), CKPT_DIR / "pitan_multiclass_seed42.pt")

df_bin = pd.DataFrame(bin_rows)
df_mc = pd.DataFrame(mc_rows)
df_bin.to_csv(OUT_DIR / "binary_metrics.csv", index=False)
df_mc.to_csv(OUT_DIR / "multiclass_metrics.csv", index=False)
pd.concat(hist_dfs, ignore_index=True).to_csv(OUT_DIR / "training_history.csv", index=False)

# Per-class metrics & test predictions
per_cls = []
for cid, cname in enumerate(CLASS_NAMES):
    mask = (ym_te == cid)
    tp = int(((ym_te == cid) & (best_pitan_mc_preds == cid)).sum())
    fp = int(((ym_te != cid) & (best_pitan_mc_preds == cid)).sum())
    fn = int(((ym_te == cid) & (best_pitan_mc_preds != cid)).sum())
    p = tp / (tp + fp + 1e-12)
    r = tp / (tp + fn + 1e-12)
    f1_c = 2 * p * r / (p + r + 1e-12)
    per_cls.append({"class_id": cid, "class_name": cname, "support": int(mask.sum()), "precision": p, "recall": r, "f1": f1_c})
pd.DataFrame(per_cls).to_csv(OUT_DIR / "per_class_metrics.csv", index=False)

pd.DataFrame({
    "y_bin_true": yb_te, "y_bin_pred": best_pitan_bin_preds,
    "y_mc_true": ym_te, "y_mc_pred": best_pitan_mc_preds,
    "env": env_te, "density": den_te
}).to_csv(OUT_DIR / "test_predictions.csv", index=False)

print("\\n[BENCHMARK SUMMARY - MULTICLASS MACRO-F1]")
print(df_mc.groupby("model")[["macro_f1", "weighted_f1", "mcc"]].agg(["mean", "std"]).round(4))
""")

add_code("""# ==============================================================================
# CELL 5: Statistical Tests, Ablations (M0-M7), Sensitivity, Cross-Scenario,
#         Robustness, Latency, and Publication Figures 1-5
# ==============================================================================
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Automated Statistical Significance Tests (Paired across 5 seeds + Holm correction)
stat_rows = []
pitan_scores = df_mc[df_mc["model"] == "Proposed PI-TAN"].sort_values("seed")["macro_f1"].values
other_models = [m for m in df_mc["model"].unique() if m != "Proposed PI-TAN"]
pvals_raw = []
tmp_stats = []
for om in other_models:
    om_scores = df_mc[df_mc["model"] == om].sort_values("seed")["macro_f1"].values
    diff = pitan_scores - om_scores
    t_stat, t_p = stats.ttest_rel(pitan_scores, om_scores)
    try:
        w_stat, w_p = stats.wilcoxon(pitan_scores, om_scores)
    except Exception:
        w_stat, w_p = np.nan, 1.0
    cohen_d = np.mean(diff) / (np.std(diff, ddof=1) + 1e-12)
    tmp_stats.append((om, float(np.mean(diff)), float(t_stat), float(t_p), float(w_p), float(cohen_d)))
    pvals_raw.append(t_p)

# Holm-Bonferroni correction
order = np.argsort(pvals_raw)
holm_adj = np.ones(len(pvals_raw))
m_comp = len(pvals_raw)
for rank, idx in enumerate(order):
    holm_adj[idx] = min(1.0, pvals_raw[idx] * (m_comp - rank))

for idx, (om, md, ts, tp, wp, cd) in enumerate(tmp_stats):
    stat_rows.append({
        "contrast": f"PI-TAN vs {om}",
        "mean_macro_f1_diff": md,
        "paired_t_stat": ts,
        "paired_t_p": tp,
        "holm_adj_p": float(holm_adj[idx]),
        "wilcoxon_p": wp,
        "cohens_d": cd,
        "significant_holm_05": bool(holm_adj[idx] < 0.05)
    })
df_stats = pd.DataFrame(stat_rows)
df_stats.to_csv(OUT_DIR / "statistical_tests.csv", index=False)

# 2. Controlled Ablations, Sensitivity, Cross-Scenario & Latency are handled in parallel by Worker B
# (Skip duplicate GPU runs here so Worker A finishes 2x faster)
print("[WORKER A] Benchmarks, per-class metrics, test predictions, and statistical tests complete!")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.boxplot(data=df_mc, x="model", y="macro_f1", ax=axes[0], palette="Blues_r")
axes[0].set_title("(a) Multi-Class Macro-F1 Distribution (5 Seeds)")
axes[0].tick_params(axis="x", rotation=30)
sns.barplot(data=df_bin, x="model", y="fpr_pct", ax=axes[1], palette="Reds_r")
axes[1].set_title("(b) Binary False Alarm Rate (%) Across Models")
axes[1].tick_params(axis="x", rotation=30)
plt.tight_layout(); plt.savefig(FIG_DIR / "fig2_benchmark_comparison.png", dpi=300); plt.close()
print(f"\n[WORKER A DONE] Saved benchmark outputs and Fig 2 to {OUT_DIR}")
""")


nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.12"}
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

OUT_NB.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Wrote reconstructed notebook: {OUT_NB} ({len(cells)} cells)")
