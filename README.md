# Physics-Informed Temporal Attention Networks (PI-TAN) for Multi-Class Vehicular Misbehavior Detection

[![CI](https://github.com/umertanveer25/PI-TAN-VeReMi-NextGen/actions/workflows/verify-artifacts.yml/badge.svg)](https://github.com/umertanveer25/PI-TAN-VeReMi-NextGen/actions/workflows/verify-artifacts.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)
[![Dataset](https://img.shields.io/badge/Dataset-VeReMi%20NextGen%20(Zenodo%2019665762)-2ea44f?style=flat-square)](https://zenodo.org/records/19665762)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20%7C%20CUDA%20T4-ee4c2c?style=flat-square)](https://pytorch.org/)
[![Task](https://img.shields.io/badge/Task-Binary%20%26%2016--Class%20CAM%20MDS-1f6feb?style=flat-square)](#key-results)
[![Parameters](https://img.shields.io/badge/Parameters-235%2C734%20(0.899%20MB)-6e7781?style=flat-square)](#computational-complexity--batch-1-latency)

Official experimental codebase, trained checkpoint, verified CSV/JSON artifacts, and publication-grade figures for **PI-TAN** evaluated on the **2026 VeReMi NextGen** 5G NR-V2X Cooperative Awareness Message (CAM) benchmark.

---

## Architecture Overview

![PI-TAN End-to-End Architecture](figures/fig1_architecture.png)

PI-TAN processes 10-message sliding windows ($W=10$) of **14 receiver-accessible kinematic features** without raw geographical coordinates, combining:
1. **Input Projection:** `Linear(14 -> 128) + LayerNorm + GELU`
2. **Temporal Encoder:** 2-layer Bidirectional GRU (`hidden_dim = 64` per direction, output `128`, `dropout = 0.2`)
3. **Temporal Attention:** 4-head Scaled Dot-Product Self-Attention ($d_k = 32$) with residual connection, LayerNorm, and attention pooling
4. **Dual Heads & Benign-Masked Physics Loss:**
   - **Classification Head (D1):** `128 -> 64 (GELU, Dropout 0.2) -> C` ($C=2$ binary or $C=16$ multi-class) trained with power-0.25 smoothed class-weighted Focal Loss ($\gamma = 1.0$)
   - **Physics Consistency Head (D2):** `128 -> 5` predicting normalized $[\hat{v}, \hat{a}, \hat{j}, \hat{r}_{pv}, \hat{r}_{va}]$ evaluated **strictly on benign training sequences** ($y_{\text{bin}} = 0$) via $\mathcal{L}_{\text{phys}} = \mathcal{L}_{\text{pv}} + \mathcal{L}_{\text{va}} + \mathcal{L}_{\text{aj}} + \mathcal{L}_{\text{bounds}}$ ($\lambda_{\text{phys}} = 0.15$) so malicious telemetry is never forced toward physical plausibility.

---

## Benchmark Protocol & Leakage Controls

All experiments ingest the official **VeReMi NextGen v1.0.0** archives from [Zenodo Record 19665762](https://zenodo.org/records/19665762) (coupled Eclipse MOSAIC 25.2, SUMO 1.25.0, OMNeT++ 6.1, INET 4.5.4 over the **InTAS Ingolstadt, Germany** road network):

- **4 Traffic Scenarios:** `InTAS_urban_2`, `InTAS_urban_7`, `InTAS_highway_2`, `InTAS_highway_7`
- **16 Classes:** `Benign` (`attacker == 0`, strictly preserved even inside attack archives) + **15 attack categories** (`accelerationMultiplication`, `constantPositionOffset`, `constantSpeedOffset`, `dataReplay`, `dosAttack`, `feignedBraking`, `positionMirroring`, `randomPositionOffset`, `randomSpeedOffset`, `reversedHeading`, `suddenConstantSpeed`, `suddenStop`, `timeDelayAttack`, `trafficCongestionSybil`, `zeroSpeedReport`)
- **Zero-Leakage Guarantees:**
  - Uses official **50:10:40 Train / Validation / Test** partitions (geographically separated test area) *before* temporal windowing.
  - Deduplicates multi-receiver observations by `(partition, scenario, multiclass_label, sender_id, messageID, sendTime)` (`652,822` deduplicated CAMs in the full ingestion: `200,890` Train / `74,400` Val / `377,532` Test).
  - Fits `StandardScaler` and inverse-frequency class weights **exclusively on `Train`**.
  - Excludes absolute UTM coordinates, ground-truth flags, and simulator-only IDs from predictive features.

---

## Key Results

### 1. Binary & 16-Class Multi-Class Benchmarks (3 Independent Seeds)

| Model | Binary F1 | Binary Recall | Binary ROC-AUC | 16-Class Macro-F1 | 16-Class Weighted-F1 | 16-Class MCC |
|---|---:|---:|---:|---:|---:|---:|
| Physics Plausibility | 0.4470 | 0.2884 | 0.6958 | — | — | — |
| MLP | 0.8158 ± 0.0038 | 0.8199 ± 0.0268 | 0.8234 ± 0.0046 | 0.5060 ± 0.0044 | 0.5990 ± 0.0030 | 0.5525 ± 0.0041 |
| Random Forest | 0.8332 ± 0.0005 | 0.7549 ± 0.0035 | 0.8575 ± 0.0007 | 0.6485 ± 0.0024 | 0.6888 ± 0.0005 | 0.7224 ± 0.0010 |
| LightGBM | 0.8354 ± 0.0000 | 0.7608 ± 0.0000 | 0.8635 ± 0.0000 | 0.6786 ± 0.0000 | 0.7068 ± 0.0000 | 0.7351 ± 0.0000 |
| XGBoost | 0.8343 ± 0.0000 | 0.7599 ± 0.0000 | 0.8623 ± 0.0000 | 0.6909 ± 0.0000 | 0.7084 ± 0.0000 | 0.7399 ± 0.0000 |
| GRU | 0.8420 ± 0.0014 | 0.8131 ± 0.0200 | 0.8715 ± 0.0010 | 0.6420 ± 0.0069 | 0.7148 ± 0.0061 | 0.7000 ± 0.0115 |
| LSTM | 0.8394 ± 0.0023 | 0.8120 ± 0.0028 | 0.8680 ± 0.0007 | 0.6419 ± 0.0117 | 0.7111 ± 0.0106 | 0.6961 ± 0.0217 |
| BiLSTM | 0.8520 ± 0.0050 | 0.8067 ± 0.0086 | 0.8812 ± 0.0032 | 0.6695 ± 0.0113 | 0.7350 ± 0.0101 | 0.7372 ± 0.0187 |
| BiGRU | 0.8456 ± 0.0030 | 0.8238 ± 0.0096 | 0.8757 ± 0.0040 | 0.6706 ± 0.0157 | 0.7339 ± 0.0072 | 0.7321 ± 0.0148 |
| BiGRU+Attn | 0.8389 ± 0.0040 | 0.8279 ± 0.0138 | 0.8648 ± 0.0078 | 0.6797 ± 0.0148 | 0.7379 ± 0.0111 | 0.7387 ± 0.0193 |
| Transformer | 0.8543 ± 0.0011 | 0.8159 ± 0.0076 | 0.8844 ± 0.0005 | **0.7042 ± 0.0040** | **0.7569 ± 0.0022** | **0.7644 ± 0.0035** |
| **Proposed PI-TAN** | **0.8488 ± 0.0026** | **0.8422 ± 0.0193** | **0.8796 ± 0.0005** | **0.6952 ± 0.0029** | **0.7413 ± 0.0026** | **0.7334 ± 0.0049** |

- Under paired $t$-tests with Holm–Bonferroni correction (`results/statistical_tests.csv`), PI-TAN significantly outperforms MLP ($p_{\text{Holm}}=0.0015$, $d=47.41$), Random Forest ($p_{\text{Holm}}=0.0029$, $d=31.93$), and GRU ($p_{\text{Holm}}=0.0323$, $d=9.05$), while achieving the lowest cross-seed variance ($\pm 0.0029$) among neural models.

![Benchmark Comparison](figures/fig2_benchmark_comparison.png)

### 2. Controlled Ablation Study & Training Dynamics

| Variant | Accuracy | Macro-F1 | Weighted-F1 | MCC |
|---|---:|---:|---:|---:|
| `M0: Full PI-TAN` | 0.7828 ± 0.0014 | 0.7030 ± 0.0014 | 0.7475 ± 0.0006 | 0.7454 ± 0.0015 |
| `M1: w/o Physics Loss` | 0.7843 ± 0.0111 | 0.7049 ± 0.0059 | 0.7493 ± 0.0062 | 0.7473 ± 0.0125 |
| `M2: w/o Multi-Head Attn` | 0.7931 ± 0.0032 | 0.7096 ± 0.0012 | 0.7538 ± 0.0021 | 0.7573 ± 0.0037 |
| `M3: w/o Bi-GRU` | 0.7681 ± 0.0171 | 0.6838 ± 0.0058 | 0.7368 ± 0.0091 | 0.7276 ± 0.0181 |
| `M4: w/o Focal Loss (CE)` | 0.7975 ± 0.0033 | 0.7115 ± 0.0055 | 0.7564 ± 0.0031 | 0.7629 ± 0.0037 |
| `M5: Single-Message W=1` | 0.6927 ± 0.0140 | 0.5804 ± 0.0036 | 0.6531 ± 0.0053 | 0.6387 ± 0.0147 |

![Ablation Study](figures/fig3_ablation_study.png)
![Training Dynamics](figures/fig4_training_dynamics.png)

### 3. Computational Complexity & Batch-1 Latency (NVIDIA Tesla T4)

Measured with `batch_size = 1`, `50` warm-up iterations, `300` timed runs, and `torch.cuda.synchronize()`:

| Model | Params | Size (MB) | Mean (ms) | Median (ms) | P95 (ms) | P99 (ms) | Throughput (seq/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 11,216 | 0.043 | 0.1944 | 0.1886 | 0.2386 | 0.3076 | 5,144.3 |
| BiLSTM | 149,584 | 0.571 | 0.4488 | 0.4480 | 0.4945 | 0.5332 | 2,228.3 |
| Transformer | 276,176 | 1.054 | 0.8144 | 0.7955 | 0.9043 | 1.1836 | 1,227.8 |
| **Proposed PI-TAN** | **235,734** | **0.899** | **1.0121** | **0.9827** | **1.1036** | **1.2327** | **988.0** |

![Confusion Matrix and Latency](figures/fig5_confusion_and_latency.png)

---

## Repository Structure & Artifacts

```text
PI-TAN-VeReMi-NextGen/
├── README.md
├── requirements.txt
├── .gitignore
├── checkpoints/
│   └── pitan_multiclass_seed42.pt        # Trained 16-class PI-TAN weights (235,734 params)
├── figures/
│   ├── fig1_architecture.png             # End-to-end architecture diagram
│   ├── fig2_benchmark_comparison.png     # 16-class Macro-F1 & binary F1 across 12 models
│   ├── fig3_ablation_study.png           # M0–M5 controlled ablation bars
│   ├── fig4_training_dynamics.png        # Focal + Physics loss & Val Macro-F1 curves
│   └── fig5_confusion_and_latency.png    # Annotated 16-class confusion matrix & T4 latency
├── notebooks/
│   ├── 01_pitan_benchmarks.ipynb         # Official Zenodo ingestion + 3-seed benchmarks
│   └── 02_pitan_ablations_robustness.ipynb # M0–M5 ablations, sensitivity, E1–E4, noise & latency
├── scripts/
│   ├── build_benchmark_notebook.py       # Programmatic generator for notebook 01
│   ├── build_ablation_notebook.py        # Programmatic generator for notebook 02
│   ├── generate_stats_and_fig2.py        # Reproduces results/statistical_tests.csv & fig2
│   └── generate_fig5.py                  # Reproduces fig5 from test_predictions & latency CSVs
└── results/
    ├── dataset_manifest.csv              # Per-archive Train/Val/Test CAM counts
    ├── dataset_statistics.csv            # 16-class sample distribution across partitions
    ├── feature_definitions.csv           # Mathematical definitions & units for 14 features
    ├── experiment_config.json            # Full hyperparameter & hardware configuration
    ├── binary_metrics.csv                # Per-seed binary classification metrics
    ├── multiclass_metrics.csv            # Per-seed 16-class classification metrics
    ├── per_class_metrics.csv             # Per-attack precision, recall, F1, & support
    ├── test_predictions.csv              # Ground-truth & PI-TAN predictions on official test set
    ├── statistical_tests.csv             # Paired t-tests, Wilcoxon, Holm adj. p, Cohen's d
    ├── ablation_results.csv              # M0–M5 ablation metrics across 3 seeds
    ├── training_history.csv              # Epoch-wise Focal Loss, Physics Loss, & Val Macro-F1
    ├── sensitivity_results.csv           # lambda_phys & attention head count sweeps
    ├── robustness_results.csv            # Cross-scenario (E1–E4) & Gaussian noise sweeps
    └── complexity_latency.csv            # Params, FP32 size, & batch-1 T4 latency percentiles
```

---

## Quickstart & Reproducibility

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run full benchmarks or ablations (downloads official VeReMi NextGen archives automatically):**
   - Open `notebooks/01_pitan_benchmarks.ipynb` (recommended on GPU) to reproduce ingestion, training, and `binary_metrics.csv` / `multiclass_metrics.csv` / `per_class_metrics.csv` / `test_predictions.csv`.
   - Open `notebooks/02_pitan_ablations_robustness.ipynb` to reproduce `ablation_results.csv`, `sensitivity_results.csv`, `robustness_results.csv`, `complexity_latency.csv`, and `training_history.csv`.
3. **Regenerate statistical tests and Figures 2 & 5 locally from `results/`:**
   ```bash
   python scripts/generate_stats_and_fig2.py
   python scripts/generate_fig5.py
   ```

---

## Known Limitations & Scope

- **Physically Plausible Evasion:** Attacks that preserve frame-to-frame relative kinematics—specifically `constantPositionOffset` (F1 `0.0000`) and `timeDelayAttack` (F1 `0.0004`)—evade single-sender relative-displacement detectors and require multi-vehicle spatial cross-checking.
- **Hardware Scope:** Latency benchmarks were measured on an NVIDIA Tesla T4 GPU rather than an automotive-grade embedded OBU (e.g., NVIDIA DRIVE Orin or Qualcomm Snapdragon Ride), and no closed-loop vehicle control or hardware-in-the-loop (HIL) validation was performed.

---

## Citation

If you use the **VeReMi NextGen** benchmark, please cite the dataset authors:

```bibtex
@inproceedings{hermann2026vereminextgen,
  author    = {Hermann, Artur and Remmers, Jan-Niklas and Eisermann, Dennis and Erb, Benjamin and Kargl, Frank},
  title     = {VeReMi NextGen: A Dataset for Evaluating Misbehavior Detection Systems in VANETs},
  booktitle = {2026 IEEE Vehicular Networking Conference (VNC)},
  year      = {2026},
  pages     = {1--8},
  doi       = {10.1109/vnc69225.2026.11629123}
}
```
