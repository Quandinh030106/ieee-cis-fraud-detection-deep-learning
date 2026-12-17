# 🛡️ An Empirical Investigation & Deep Learning Tabular Architecture for Fraud Detection

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Course Project](https://img.shields.io/badge/Course-DS201%20UIT-green.svg)](https://www.uit.edu.vn/)
[![Benchmark](https://img.shields.io/badge/Benchmark-IEEE--CIS-yellow.svg)](https://www.kaggle.com/c/ieee-fraud-detection)

**Author:** Dinh Pham Anh Quan (Student ID: 24521425)  
**Faculty:** Faculty of Information Science and Engineering, University of Information Technology (UIT), VNU-HCM  
**Course:** DS201 — Deep Learning in Data Science  
**Instructor:** Faculty of Information Science and Engineering  

---

## 📌 Executive Summary & Research Motivation

Financial fraud detection on e-commerce transaction streams presents extreme challenges:
1. **Severe Class Imbalance:** Fraudulent transactions account for only **~3.50%** of total observations.
2. **Extreme Heterogeneity & Missingness:** Raw data joins high-volume transactional logs (590,540 rows) with sparsely observed client device telemetry (only **24.42%** populated). Over 47.9% of attributes suffer from $>70\%$ missingness.
3. **Severe Multicollinearity:** 339 anonymized Vesta-engineered features ($V1-V339$) introduce severe dimension redundancy and gradient divergence in neural models.
4. **Chronological Concept Drift:** Transaction dynamics shift over time, rendering naive random $K$-Fold cross-validation vulnerable to severe future look-ahead data leakage.

This project delivers an end-to-end, leakage-free empirical investigation and deep tabular neural network pipeline on the **IEEE-CIS Fraud Detection Benchmark**.

---

## 🔬 Core Empirical Contributions & Breakthroughs

1. **49 Official Categorical Entities Resolved:**
   - Heuristics identify only 31 text columns. We uncover **18 numerical-encoded categorical columns** (e.g., $card1-card5$, $addr1, addr2$, $id\_13-id\_26, id\_32$) that must strictly be mapped through **Entity Embedding** layers ($d_i = \min(50, \lfloor \sqrt{K_i}/2 \rfloor + 2)$) to prevent false linear ordering.
2. **Reverse-Engineering Obfuscated Hardware Telemetry:**
   - $id\_14$ acts as a discrete 60-minute client timezone offset exposing geographic discrepancies.
   - $id\_32$ reveals display color depth, isolating headless automated fraud bot attacks (depth $= 0.0$).
3. **Non-Parametric Statistical Separation:**
   - **Kolmogorov-Smirnov ($D_{\text{KS}}$):** Evaluated over 382 numerical features. Top separation features: `V258` ($D_{\text{KS}}=0.4621$), `D5` ($0.4371$), `V257` ($0.4360$), `V265` ($0.4179$).
   - **Information Value (IV):** Evaluated over 49 categorical features. Top predictors: `R_emaildomain` ($0.6036$), `id_19` ($0.5652$), `id_17` ($0.5652$), `ProductCD` ($0.5576$).
4. **15-Cluster Null-Pattern Decomposition of 339 V-Features:**
   - Decomposes 339 collinear $V$-attributes into exactly 15 null-mask clusters.
   - **Strategy A (V15):** Compresses to 15 elite cluster representatives.
   - **Strategy B (VPCA):** Preserves $>85\%$ variance using cluster-wise PCA (45 orthogonal components).
5. **Leakage-Free Temporal Validation Topology:**
   - Chronological partition at $TransactionDT = 11,246,665$:
     - **Train:** 442,905 transactions ($75.00\%$)
     - **Validation:** 147,635 transactions ($25.00\%$)
     - **Test:** 506,691 transactions

---

## 📊 Diagnostic Visualizations

| Chronological Concept Drift | Feature Predictive Power (KS & IV) |
| :---: | :---: |
| ![Concept Drift](outputs/figures/concept_drift.png) | ![Feature Ranking](outputs/figures/feature_ranking_plot.png) |

| V-Cluster Multicollinearity Heatmap |
| :---: |
| ![V-Cluster Heatmap](outputs/figures/v_cluster_heatmap.png) |

---

## 📁 Repository Structure

```text
├── data/
│   ├── raw/ieee-fraud-detection/      # Raw Kaggle CSVs (git-ignored)
│   └── processed/                     # High-performance Parquet datasets & metadata
│       ├── train_v15.parquet          # 442,905 rows, 110 columns (24.7 MB)
│       ├── val_v15.parquet            # 147,635 rows, 110 columns (8.4 MB)
│       ├── test_v15.parquet           # 506,691 rows, 109 columns (28.7 MB)
│       ├── train_vpca.parquet         # 442,905 rows, 140 columns (48.1 MB)
│       ├── val_vpca.parquet           # 147,635 rows, 140 columns (16.7 MB)
│       ├── test_vpca.parquet          # 506,691 rows, 139 columns (57.5 MB)
│       ├── label_encoders.pkl         # 49-feature dictionary encoders
│       ├── scaler_v15.pkl & scaler_vpca.pkl
│       ├── metadata_v15.json & metadata_vpca.json
│       ├── metadata_enriched.json     # 64 Cats + 317 Enriched Numerics schema
│       └── enriched_artifacts.pkl     # RankGauss QT, post-scaler, OOF TE & clean V-PCA
├── eda/
│   ├── 04_data_mining_contrast.py     # Non-parametric statistical contrast & PCA
│   ├── inspect_categories.py          # Value auditor for official 49 categoricals
│   └── scan_anomalies.py              # Sentinel, clock-drift & null auditor
├── outputs/
│   ├── figures/                       # Publication-grade PNG charts
│   ├── presentation_assets/           # 11 slide-ready 300 DPI PNG visuals for Canva/PPTX
│   ├── ks_test_results.csv            # 382 numerical features ranked by KS stat
│   ├── iv_results.csv                 # 49 categorical features ranked by IV
│   ├── v_clusters_summary.csv         # 15 V-clusters summary table
│   ├── v_cluster_config.json          # V-cluster feature map
│   ├── v_pca_dimensions.json          # Components per cluster
│   ├── v_pca_transformers.pkl         # Cluster-wise PCA transformers
│   ├── xai_pillar_importance.csv      # 9-pillar full-Val permutation sensitivity
│   ├── xai_integrated_gradients.csv   # 379-feature Embedding-space IG attribution
│   ├── xai_shap_summary.csv           # Antithetic Monte-Carlo SHAP feature ranking
│   ├── xai_shap_beeswarm_data.csv     # Per-sample SHAP values & normalized intensities
│   ├── xai_case_studies.json          # Local SHAP waterfall decompositions (3 cases)
│   ├── DS201_Fraud_Detection_Slides.pptx # Complete 16-slide 16:9 PowerPoint presentation
│   └── CANVA_SLIDE_GUIDE.md           # Canva assembly blueprint & Q&A defense sheet
├── report/
│   └── main.tex                       # IEEE Conference LaTeX paper
├── src/
│   ├── config.py                       # Centralized Single Source of Truth
│   ├── feature_engineering.py          # Zero-leakage OOV parsers, causal velocity & OOF TE
│   ├── preprocess.py                   # Initial vectorized V15/VPCA Parquet pipeline
│   ├── preprocess_enriched.py          # Enriched RankGauss + post-scaler Parquet pipeline
│   ├── dataset.py                      # PyTorch Dataset & FastTensorBatchLoader
│   ├── losses.py                       # BinaryFocalLoss & WeightedBCELoss
│   ├── models.py                       # TabularEntityEmbeddingNN & RegularizedDCNTabularNN
│   ├── train.py                        # Training loop, Early Stopping & Schedulers
│   ├── evaluate.py                     # ROC-AUC, PR-AUC & optimal threshold tuning
│   ├── run_experiments.py              # Initial V15/VPCA benchmark runner
│   ├── run_enriched_experiments.py     # Enriched data & DCN-ResNet ablation runner
│   ├── run_regularized_tuning.py       # Anti-memorization ColDrop + EmbWD tuning
│   ├── generate_submission.py          # Baseline VPCA Kaggle submission generator
│   ├── generate_enriched_submission.py # Enriched DCN Ensemble Kaggle submission generator
│   ├── explainability_shap.py          # Pillar Permutation, IG & Monte-Carlo SHAP XAI suite
│   ├── build_presentation_assets.py    # 300 DPI presentation visual generator (11 PNGs)
│   └── build_pptx_deck.py              # Automated 16-slide 16:9 PowerPoint deck builder
├── .gitignore                         # Configured to protect against bulky raw CSVs
├── requirements.txt                   # Dependency environment specification
└── README.md                          # Comprehensive project documentation
```

---

## ⚙️ Quickstart & Reproduction

> [!IMPORTANT]
> **Lưu ý về Dữ liệu (Dataset Notice):**
> * Repository **ĐÃ BAO GỒM TOÀN BỘ dữ liệu Parquet đã tiền xử lý** trong thư mục `data/processed/` cùng các mô hình scaler, encoders và đồ thị chẩn đoán trong `outputs/`!
> * Bạn **KHÔNG CẦN tải lại 1.3 GB file CSV thô** nếu chỉ muốn huấn luyện mô hình baseline `V15/VPCA` (`python src/run_experiments.py`) hoặc xem trước các điểm số / đồ thị / checkpoint đã lưu trong `outputs/` và `saved_models/`.
> * Riêng 3 file `*_enriched.parquet` (>135MB vượt giới hạn GitHub) được đưa vào `.gitignore` — nếu muốn chạy lại pipeline làm giàu từ đầu hoặc sửa đổi feature, tải Kaggle CSV vào `data/raw/ieee-fraud-detection/` và chạy `python src/preprocess_enriched.py`. File dự đoán Kaggle tốt nhất (`submission_enriched.csv.gz`) đã có sẵn trong `outputs/`.

### 1. Environment Setup
```bash
# Clone the repository
git clone https://github.com/Quandinh030106/ieee-cis-fraud-detection-deep-learning.git
cd ieee-cis-fraud-detection-deep-learning

# Install dependencies
pip install -r requirements.txt
```

### 2. Data Mining & Statistical Contrast
```bash
python eda/04_data_mining_contrast.py
```
*Outputs: `outputs/ks_test_results.csv`, `outputs/iv_results.csv`, `outputs/v_clusters_summary.csv`, and all figures in `outputs/figures/`.*

### 3. High-Performance Preprocessing Pipeline
```bash
python src/preprocess.py
```
*Outputs: `train_v15.parquet`, `val_v15.parquet`, `test_v15.parquet`, `train_vpca.parquet`, `val_vpca.parquet`, `test_vpca.parquet`, scalers, and encoders in `data/processed/`.*

### 4. Run Deep Learning Benchmarks & Enriched Pipeline
```bash
# Baseline & VPCA Benchmarks
python src/run_experiments.py

# Enriched Zero-Leakage Feature Engineering + Regularized DCN-ResNet Benchmarks
python src/preprocess_enriched.py
python src/run_enriched_experiments.py
python src/run_regularized_tuning.py
python src/generate_enriched_submission.py

# Explainable AI (XAI) & Presentation Suite (SHAP, 300 DPI Canva PNGs, 16-Slide PPTX)
python src/explainability_shap.py
python src/build_presentation_assets.py
python src/build_pptx_deck.py
```

---

## 🔍 Explainable AI (XAI) & Presentation Suite

1. **Global & Local SHAP Explainability (`src/explainability_shap.py`)**:
   - **Full-Validation Pillar Permutation ($N=147,635$):** Quantifies domain signal importance directly on the 4-DCN ensemble (`OOF Risk & Entity Profiles`: `-0.2071 PR-AUC` / `35.18%`; `C-Count Ratios & Velocity`: `-0.2002 PR-AUC` / `34.01%`; `Clean V-PCA & Top-V`: `-0.0916 PR-AUC` / `15.56%`).
   - **Embedding-Space Integrated Gradients ($N=2,048$) & Antithetic Monte-Carlo SHAP ($N=240$):** Confirms top individual risk drivers (`oof_te_card1_addr1`, `oof_te_card1_Pemail`, `C1_logdiff_C13`, `C2_logdiff_C14`, `C11`) align monotonically with domain intuition.
   - **Local Transaction Waterfalls (`outputs/xai_case_studies.json`):** Decomposes exact fraud detections (`TransactionID 3522630` at `97.8%`, `3431896` at `78.5%`) and safe clearance (`3429912` at `1.3%`) from baseline $\phi_0 = 4.60\%$.
2. **Presentation Deck & Canva Visual Assets**:
   - Ready-to-present 16-slide 16:9 PowerPoint deck at [`outputs/DS201_Fraud_Detection_Slides.pptx`](outputs/DS201_Fraud_Detection_Slides.pptx) using `Bahnschrift` + `Segoe UI` typography and dedicated data-adjustment rationale slides.
   - 11 clean 300 DPI slide-ready visuals in `outputs/presentation_assets/` paired with [`outputs/CANVA_SLIDE_GUIDE.md`](outputs/CANVA_SLIDE_GUIDE.md).

---

## 📊 Benchmark Results & Experimental Evaluation

Evaluated strictly on the chronological out-of-time validation partition ($N_{\text{val}} = 147,635$, Fraud Prevalence = $3.45\%$), with decision threshold $\tau^*$ calibrated for maximum $F_1$-score:

| Model Architecture | Feature Space | Objective Function | ROC-AUC | PR-AUC | $F_1$-Score | Precision | Recall | TP | FP | $\tau^*$ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | Numerical $V_{15}$ Only | Weighted Cross-Entropy | 0.8409 | 0.2075 | 0.3479 | 34.25% | 35.35% | 1,803 | 3,462 | 0.8602 |
| **Tabular Entity-Embedding NN** | 49 Cats + $V_{15}$ | Weighted BCE | 0.8856 | 0.4760 | 0.4769 | 51.72% | 44.24% | 2,256 | 2,106 | 0.9038 |
| **Tabular Entity-Embedding NN** | 49 Cats + $V_{15}$ | Focal Loss ($\alpha=0.25, \gamma=2.0$) | 0.8832 | 0.4745 | 0.4771 | 51.03% | 44.80% | 2,285 | 2,193 | 0.3064 |
| **Tabular Entity-Embedding NN** | 49 Cats + Orthogonal VPCA | Focal Loss ($\alpha=0.25, \gamma=2.0$) *(Kaggle Public: 0.8817 / Private: 0.8608)* | 0.8875 | 0.4887 | 0.4909 | 51.75% | 46.69% | 2,381 | 2,220 | 0.3088 |
| **Tabular Entity-Embedding NN** | 64 Cats + Enriched (317 Num) | Focal Loss ($\alpha=0.25, \gamma=2.0$) | 0.8927 | 0.4822 | 0.4893 | 54.67% | 44.27% | 2,258 | 1,872 | 0.3592 |
| **Regularized DCN-ResNet** | 64 Cats + Enriched (317 Num) | Focal Loss (EmbDrop=0.20) | 0.8927 | 0.5401 | 0.5448 | 61.23% | **49.08%** | **2,503** | 1,585 | 0.3124 |
| **Regularized DCN-ResNet** | 64 Cats + Enriched (317 Num) | Binary Cross-Entropy | 0.8944 | 0.5147 | 0.5284 | 60.02% | 47.20% | 2,407 | 1,603 | 0.2162 |
| **Anti-Mem DCN-ResNet** | 62 Cats + Enriched (317 Num) | BCE (ColDrop=0.25, EmbWD=0.02) | **0.9044** | 0.5344 | 0.5333 | 59.99% | 48.00% | 2,448 | 1,633 | 0.2576 |
| **Anti-Mem DCN-ResNet** | 62 Cats + Enriched (317 Num) | Focal ($\alpha=0.5, \gamma=1.5$, ColDrop) | 0.9033 | 0.5336 | 0.5313 | 60.08% | 47.63% | 2,429 | 1,614 | 0.3858 |
| **Deep Ensemble (4 DCN-ResNet)** 🏆 | **Enriched Feature Space (317 Num)** | **Multi-Objective Blend (BCE + Focal)** | **0.9062** | **0.5473** | **0.5456** | **64.15%** | 47.47% | 2,421 | **1,353** | 0.3167 |

### Kaggle Official Test Leaderboard Verification (506,691 Transactions):
* **Baseline VPCA (`submission.csv`)**: Public ROC-AUC = `0.881700` | Private ROC-AUC = `0.860766`
* **Enriched DCN Ensemble (`submission_enriched.csv.gz`)**: Public ROC-AUC = **`0.901005`** (**+0.0193**) | Private ROC-AUC = **`0.874829`** (**+0.0141**)

### Key Experimental Insights:
1. **Eliminating Outlier & OOV Breakdowns**: Replacing un-logged PCA (`max|z| = 1514.4`) with `signed_log1p` PCA + RankGauss (`max|z| = 8.0`), semantic browser/OS/device parsers (`81.8%` Test OOV reduced to `0%`), FX decimals (`>2` decimal places: 11.72% vs 2.54% fraud), C-count ratios (`KS = 0.4274`), causal multi-window entity velocities (`uid`, `card1_addr1`, `card1_Pemail`, `dfp`), and 5-fold TrainSplit OOF Target Encoding lifted validation performance immediately even on identical network weights (`0.8875 -> 0.8927`).
2. **DCN-v2 Cross Layers (+10.5% Relative PR-AUC)**: Parallel low-rank feature crosses explicitly model multiplicative interactions (e.g., amount anomaly $\times$ device mismatch), surging PR-AUC to **0.5401** and capturing **2,503 frauds** while cutting false alarms to **1,585**.
3. **Anti-Memorization Entity Regularization (Single Model > 0.904 ROC-AUC)**: Pruning redundant 1.6M-parameter compound ID embeddings (`card1_addr1_cat`, `card1_Pemail_cat`) and applying Entity-Token Column Dropout (`0.25`) + decoupled Embedding Weight Decay (`0.02`) prevented epoch-2 ID overfitting, elevating single-model ROC-AUC to **0.9044** with 60% fewer parameters (4.26 MB).
4. **Pure Deep Learning Ensemble**: Combining the 4 DCN-ResNet variants attains **0.9062 ROC-AUC**, **0.5473 PR-AUC**, and **64.15% Precision** (**1,353** false alarms vs baseline's **3,462** — a **60.9% reduction** in false alerts!). Ready-to-submit predictions are exported at [`outputs/submission_enriched.csv.gz`](outputs/submission_enriched.csv.gz).

---

## 📜 Scientific Paper
The complete manuscript is authored in LaTeX using the standard IEEE Conference format at [`report/main.tex`](report/main.tex), containing formal mathematical formulations, empirical missingness topology, and benchmark results.

---

## ⚖️ License & Acknowledgements
- **Benchmark Dataset:** [IEEE Computational Intelligence Society (IEEE-CIS) Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection), organized in partnership with Vesta Corporation.
- Developed as part of coursework **DS201 - Deep Learning in Data Science** at University of Information Technology (UIT), VNU-HCM.
