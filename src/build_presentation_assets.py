import sys
import os
import json
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
mpl_dir = Path(__file__).resolve().parent.parent / "outputs" / ".matplotlib"
mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(mpl_dir)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import DATA_PROCESSED_DIR, OUTPUTS_DIR, TRAIN_VAL_SPLIT_DT

ASSETS_DIR = OUTPUTS_DIR / "presentation_assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

# Cohesive Executive Color Palette
NAVY = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
GRID_C = "#E2E8F0"
BLUE = "#2563EB"
SKY = "#0284C7"
TEAL = "#0D9488"
GREEN = "#059669"
CORAL = "#E11D48"
AMBER = "#D97706"
PURPLE = "#7C3AED"
BG_LIGHT = "#F8FAFC"

plt.rcParams.update({
    "font.family": "Segoe UI",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "axes.titlesize": 14.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "text.color": NAVY,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _clean_ax(ax, grid_axis="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID_C, linestyle="--", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)


def fig_01_problem_challenge_drift():
    print("[1/10] Building 01_problem_challenge_drift.png...")
    tr = pd.read_parquet(DATA_PROCESSED_DIR / "train_v15.parquet", columns=["TransactionDT", "isFraud"])
    va = pd.read_parquet(DATA_PROCESSED_DIR / "val_v15.parquet", columns=["TransactionDT", "isFraud"])
    df = pd.concat([tr, va], ignore_index=True)
    df["Week"] = (df["TransactionDT"] // 604800).astype(int)
    w = df.groupby("Week").agg(total=("isFraud", "count"), fraud_rate=("isFraud", "mean")).reset_index()

    fig = plt.figure(figsize=(14, 6.2), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 2.0], wspace=0.22)

    # Left Panel: Class Imbalance & Structural Sparsity
    ax0 = fig.add_subplot(gs[0])
    cats = ["Legitimate\n(96.50%)", "Fraudulent\n(3.50%)"]
    vals = [96.50, 3.50]
    bars = ax0.bar(cats, vals, color=[TEAL, CORAL], width=0.52, edgecolor="none")
    ax0.set_ylim(0, 112)
    ax0.set_ylabel("Share of Transactions (%)", fontweight="bold")
    ax0.set_title("Extreme 27.5 : 1 Class Imbalance", pad=12)
    _clean_ax(ax0, "y")
    for b, v, cnt in zip(bars, vals, ["569,877 tx", "20,663 tx"]):
        ax0.text(b.get_x() + b.get_width()/2, v + 2.5, f"{v:.2f}%\n({cnt})", ha="center", fontweight="bold", fontsize=11, color=NAVY)
    ax0.annotate("Only 24.4% have Identity rows\nYet Identity carries 3.8x risk!", xy=(1, 4), xytext=(0.45, 48),
                 ha="center", fontsize=10, fontweight="bold", color=CORAL,
                 bbox=dict(boxstyle="round,pad=0.5", fc="#FFF1F2", ec=CORAL, lw=1.2))

    # Right Panel: Chronological Concept Drift & Out-of-Time Partition
    ax1 = fig.add_subplot(gs[1])
    ax2 = ax1.twinx()
    split_w = TRAIN_VAL_SPLIT_DT / 604800.0

    ax1.bar(w["Week"], w["total"], color="#BFDBFE", alpha=0.8, label="Weekly Volume", width=0.75)
    ax2.plot(w["Week"], w["fraud_rate"] * 100, color=CORAL, marker="o", lw=2.5, markersize=5, label="Weekly Fraud Rate (%)")

    ax1.axvline(split_w, color=NAVY, linestyle="--", lw=2.0)
    ax1.axvspan(0, split_w, color="#EFF6FF", alpha=0.35, zorder=0)
    ax1.axvspan(split_w, w["Week"].max() + 0.6, color="#FFF7ED", alpha=0.55, zorder=0)

    ax1.text(split_w * 0.48, 42500,
             "CHRONOLOGICAL TRAIN SPLIT\n(Days 1-130 | N=442,905)", ha="center", fontsize=9.8, fontweight="bold", color=BLUE,
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#93C5FD"))
    ax1.text((split_w + w["Week"].max()) / 2, 42500,
             "OUT-OF-TIME VAL\n(Days 130-183 | N=147,635)", ha="center", fontsize=9.8, fontweight="bold", color=AMBER,
             bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#FCD34D"))

    ax1.set_ylim(0, 54000)
    ax2.set_ylim(0, 8.0)
    ax1.set_xlabel("Chronological Timeline (Weeks | Test Span Continues at Days 213-396)", fontweight="bold")
    ax1.set_ylabel("Transaction Volume", color=BLUE, fontweight="bold")
    ax2.set_ylabel("Fraud Rate (%)", color=CORAL, fontweight="bold")
    ax1.set_title("Temporal Concept Drift: Why Random K-Fold Fails", pad=12)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=9.8)

    fig.suptitle("IEEE-CIS Fraud Detection Challenge: Imbalance & Concept Drift", fontsize=16, fontweight="bold", y=0.98)
    fig.subplots_adjust(top=0.85, bottom=0.13, left=0.07, right=0.93, wspace=0.26)
    plt.savefig(ASSETS_DIR / "01_problem_challenge_drift.png", dpi=300)
    plt.close()


def fig_02_domain_data_discoveries():
    print("[2/10] Building 02_domain_data_discoveries.png...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.2), dpi=300)

    # Panel A: TransactionAmt FX Decimals
    ax = axes[0, 0]
    labels = ["Safe Pricing\n(.95 / .99 cents)", "Normal USD\n(<=2 decimals)", "FX Conversion\n(>2 decimals!)"]
    rates = [0.74, 2.54, 11.72]
    colors = [TEAL, SLATE, CORAL]
    bars = ax.barh(labels, rates, color=colors, height=0.52)
    ax.set_xlim(0, 14.5)
    ax.set_xlabel("Fraud Rate (%)", fontweight="bold")
    ax.set_title("A. TransactionAmt Decimal Signal (15.8x Gap)", pad=10)
    _clean_ax(ax, "x")
    for b, r in zip(bars, rates):
        ax.text(r + 0.25, b.get_y() + b.get_height()/2, f"{r:.2f}%", va="center", fontweight="bold", fontsize=11)

    # Panel B: Email & Identity Structural Risk
    ax = axes[0, 1]
    labels = ["R_email Missing\n(N=453,249)", "No Identity Row\n(N=446,307)", "Identity Present\n(N=144,233)", "P == R Email\n(N=102,504)"]
    rates = [2.08, 2.09, 7.85, 9.65]
    colors = [TEAL, TEAL, AMBER, CORAL]
    bars = ax.barh(labels, rates, color=colors, height=0.55)
    ax.set_xlim(0, 12.2)
    ax.set_xlabel("Fraud Rate (%)", fontweight="bold")
    ax.set_title("B. Informative Missingness & Email Pairing", pad=10)
    _clean_ax(ax, "x")
    for b, r in zip(bars, rates):
        ax.text(r + 0.2, b.get_y() + b.get_height()/2, f"{r:.2f}%", va="center", fontweight="bold", fontsize=11)

    # Panel C: Behavioral Velocity & Device Switch (Validation Set)
    ax = axes[1, 0]
    labels = ["Same Device on UID\n(N=94,613 Val)", "Dataset Baseline\n(Val Average)", "Rapid Burst <=10 min\n(N=14,224 Val)", "UID Switched Device!\n(N=8,542 Val)"]
    rates = [3.05, 3.45, 6.59, 9.33]
    colors = [TEAL, SLATE, AMBER, CORAL]
    bars = ax.barh(labels, rates, color=colors, height=0.55)
    ax.set_xlim(0, 11.8)
    ax.set_xlabel("Out-of-Time Val Fraud Rate (%)", fontweight="bold")
    ax.set_title("C. Causal UID Velocity & Device Switch (Zero Leakage)", pad=10)
    _clean_ax(ax, "x")
    for b, r in zip(bars, rates):
        ax.text(r + 0.2, b.get_y() + b.get_height()/2, f"{r:.2f}%", va="center", fontweight="bold", fontsize=11)

    # Panel D: C-Count Ratio & Clock Window
    ax = axes[1, 1]
    labels = ["C1 <= C14 Count\n(Normal Velocity)", "Peak Safe Hour\n(13:00 UTC)", "Peak Attack Hour\n(07:00 UTC)", "C1 > C13 Count\n(Anomaly Ratio!)"]
    rates = [1.80, 2.29, 10.61, 16.21]
    colors = [TEAL, SKY, AMBER, CORAL]
    bars = ax.barh(labels, rates, color=colors, height=0.55)
    ax.set_xlim(0, 19.5)
    ax.set_xlabel("Fraud Rate (%)", fontweight="bold")
    ax.set_title("D. Non-Linear C-Ratios & Temporal Attack Hours", pad=10)
    _clean_ax(ax, "x")
    for b, r in zip(bars, rates):
        ax.text(r + 0.3, b.get_y() + b.get_height()/2, f"{r:.2f}%", va="center", fontweight="bold", fontsize=11)

    fig.suptitle("Empirical Fraud Signals Uncovered Before Modeling", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(ASSETS_DIR / "02_domain_data_discoveries.png", dpi=300)
    plt.close()


def fig_03_bugs_diagnosed_and_fixed():
    print("[3/10] Building 03_bugs_diagnosed_and_fixed.png...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), dpi=300)

    # Left: Temporal OOV Collapse Fixed
    ax = axes[0]
    cols = ["id_31\n(Browser)", "id_13\n(System ID)", "id_30\n(OS Ver)", "DeviceInfo\n(Hardware)"]
    oov_before = [81.8, 53.4, 31.5, 15.9]
    oov_after = [0.0, 0.0, 0.0, 0.0]
    x = np.arange(len(cols))
    w = 0.36

    b1 = ax.bar(x - w/2, oov_before, w, label="Raw Pipeline (Hits untrained __UNSEEN__)", color=CORAL)
    b2 = ax.bar(x + w/2, oov_after, w, label="Enriched Parsers + Numeric Proj (Family OOV = 0%)", color=TEAL)
    ax.set_xticks(x)
    ax.set_xticklabels(cols, fontweight="bold")
    ax.set_ylim(0, 98)
    ax.set_ylabel("Out-of-Vocabulary Rate on Non-Null Test (%)", fontweight="bold")
    ax.set_title("Fix #1: Eliminating Temporal OOV Collapse", pad=12)
    _clean_ax(ax, "y")
    for b, v in zip(b1, oov_before):
        ax.text(b.get_x() + b.get_width()/2, v + 1.8, f"{v:.1f}%", ha="center", fontweight="bold", color=CORAL)
    for b, v in zip(b2, oov_after):
        ax.text(b.get_x() + b.get_width()/2, v + 1.8, "0.0%", ha="center", fontweight="bold", color=TEAL)
    ax.legend(loc="upper right", frameon=True)

    # Right: Explosive |z| Outliers Fixed
    ax = axes[1]
    feats = ["PCA_c8_c3\n(Test)", "PCA_c11_c2\n(Test)", "PCA_c15_c3\n(Test)", "PCA_c13_c1\n(Test)", "id_04\n(Train)"]
    z_before = [1514.4, 1356.5, 1176.8, 571.1, 120.8]
    z_after = [8.0, 8.0, 8.0, 8.0, 8.0]
    x2 = np.arange(len(feats))

    b3 = ax.bar(x2 - w/2, z_before, w, label="Naive Linear V-PCA + StandardScaler", color=CORAL)
    b4 = ax.bar(x2 + w/2, z_after, w, label="Signed-Log1p + RankGauss + Post-Scaler (Capped |z|<=8)", color=BLUE)
    ax.set_yscale("log")
    ax.set_xticks(x2)
    ax.set_xticklabels(feats, fontweight="bold")
    ax.set_ylim(1, 22000)
    ax.set_ylabel("Max Absolute Z-Score (Log Scale)", fontweight="bold")
    ax.set_title("Fix #2: Eliminating z = 1,514 Gradient Explosions", pad=12)
    _clean_ax(ax, "y")
    for b, v in zip(b3, z_before):
        ax.text(b.get_x() + b.get_width()/2, v * 1.15, f"{v:,.1f}", ha="center", fontweight="bold", fontsize=9.5, color=CORAL)
    for b, v in zip(b4, z_after):
        ax.text(b.get_x() + b.get_width()/2, v * 1.18, "8.0", ha="center", fontweight="bold", fontsize=9.5, color=BLUE)
    ax.legend(loc="upper right", frameon=True)

    fig.suptitle("Root-Cause Audit: Two Silent Pipeline Failures Solved", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(ASSETS_DIR / "03_bugs_diagnosed_and_fixed.png", dpi=300)
    plt.close()


def fig_04_architecture_dcn_resnet():
    print("[4/10] Building 04_architecture_dcn_resnet.png...")
    fig, ax = plt.subplots(figsize=(15, 7.5), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")

    def _box(x, y, w, h, title, body, fc, ec, title_c="white", body_c=NAVY, header_h=5.2):
        outer = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.2", fc=fc, ec=ec, lw=1.8)
        ax.add_patch(outer)
        hdr = FancyBboxPatch((x, y + h - header_h), w, header_h, boxstyle="round,pad=0.35,rounding_size=1.2", fc=ec, ec=ec, lw=1.0)
        ax.add_patch(hdr)
        ax.text(x + w/2, y + h - header_h/2, title, ha="center", va="center", fontsize=10.5, fontweight="bold", color=title_c)
        ax.text(x + w/2, y + (h - header_h)/2, body, ha="center", va="center", fontsize=9.2, color=body_c, linespacing=1.4)

    def _arrow(x1, y1, x2, y2, color=SLATE):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.45", lw=2.0, color=color))

    # Title
    ax.text(50, 59.2, "Zero-Leakage Enriched Pipeline & Anti-Memorization DCN-ResNet Architecture",
            ha="center", va="center", fontsize=16, fontweight="bold", color=NAVY)
    ax.text(50, 56.2, "Chronological Split (442,905 Train -> 147,635 Val -> 506,691 Test) | Zero Look-Ahead Leakage",
            ha="center", va="center", fontsize=11, color=MUTED)

    # Column 1: Raw Input
    _box(2, 18, 17, 30, "1. Raw Data (434 Cols)",
         "Transaction Table\n(590k rows, 394 cols)\n+\nIdentity Table\n(24.4% coverage)\n\nStrict Temporal Split\n@ Day 130 (no leak)",
         "#F8FAFC", SLATE)

    # Column 2: Feature Enrichment Streams
    _box(23, 33, 22, 20, "2A. Discrete Entities (62)",
         "49 Official + 13 Zero-OOV Parsers\n(browser/OS/device/email match)\nFreq threshold (min>=3/10) so\n__UNSEEN__ trains cleanly\nPruned 1.6M redundant IDs",
         "#EFF6FF", BLUE)

    _box(23, 7, 22, 22, "2B. Enriched Numerics (317)",
         "50 Causal Streaming ([t-W, t))\n9 TrainSplit 5-Fold OOF TE\nClean Log1p V-PCA (75) + Top20 V\nC-Ratios, FX Decimals, Clock\nRankGauss + StandardScaler (|z|<=8)",
         "#F0FDFA", TEAL)

    # Column 3: Regularized Embeddings & BatchNorm
    _box(49, 34, 18, 18, "3A. Entity Embeddings",
         "Learned Lookup Tables\n+ Entity-Token ColDrop (0.25)\n+ Emb Dropout (0.30)\n+ Decoupled EmbWD (2e-2)",
         "#EFF6FF", PURPLE)

    _box(49, 10, 18, 16, "3B. Numeric Stream",
         "BatchNorm1d (317)\nPreserves exact bounded\nindicators & RankGauss scales",
         "#F0FDFA", TEAL)

    # Stem
    _box(48.8, 27.5, 18.4, 4.5, "Concat + LayerNorm + Drop", "", "#F1F5F9", NAVY, header_h=4.5)

    # Column 4: Parallel DCN-v2 + ResNet
    _box(71, 33, 15.5, 19, "4A. DCN-v2 Cross",
         "2 Low-Rank Cross Blocks\n(rank=64, LayerNorm)\nExplicit pairwise products:\ne.g. Amt x DeviceSwitch",
         "#EEF2FF", BLUE)

    _box(71, 8, 15.5, 20, "4B. Pre-Norm ResNet",
         "Dense Stem (256-d)\n3 Residual Pre-Norm\nSiLU Blocks (Drop=0.35)\nNon-linear manifold",
         "#FFF1F2", CORAL)

    # Column 5: Multi-Objective Ensemble Output
    _box(89.5, 16, 9, 28, "5. Blend",
         "Linear Head\n+\n4-Model\nEnsemble\n(BCE+Focal)\n\nVal: 0.9062\nPublic:\n0.901005",
         "#ECFDF5", GREEN)

    # Arrows
    _arrow(19.4, 38, 22.6, 42, BLUE)
    _arrow(19.4, 26, 22.6, 20, TEAL)
    _arrow(45.4, 43, 48.6, 43, BLUE)
    _arrow(45.4, 18, 48.6, 18, TEAL)
    _arrow(58, 33.6, 58, 32.4, PURPLE)
    _arrow(58, 26.4, 58, 27.1, TEAL)
    _arrow(66.4, 30.8, 70.6, 41, BLUE)
    _arrow(66.4, 28.6, 70.6, 18, CORAL)
    _arrow(86.9, 41, 89.1, 33, BLUE)
    _arrow(86.9, 18, 89.1, 27, CORAL)

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "04_architecture_dcn_resnet.png", dpi=300)
    plt.close()


def fig_05_model_progression_benchmark():
    print("[5/10] Building 05_model_progression_benchmark.png...")
    df = pd.read_csv(OUTPUTS_DIR / "benchmark_enriched_results.csv")
    # Pick the 6 milestone milestones cleanly
    picks = [0, 3, 4, 5, 8, 10]
    sub = df.iloc[picks].copy()
    short_names = [
        "1. Logistic\nBaseline\n(V15 Num)",
        "2. Entity NN\nVPCA (Prev)\n(49 Cats)",
        "3. Entity NN\nEnriched Data\n(Data Only)",
        "4. Reg DCN\nFocal\n(64 Cats)",
        "5. Anti-Mem\nDCN (BCE)\n(ColDrop)",
        "6. Champion\n4-DCN Blend\n(Enriched)"
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.0), dpi=300)
    x = np.arange(len(sub))

    # Left: ROC-AUC
    ax = axes[0]
    rocs = sub["ROC_AUC"].to_numpy()
    cols = [AMBER, SLATE, SKY, BLUE, PURPLE, GREEN]
    bars = ax.bar(x, rocs, color=cols, width=0.58)
    ax.set_ylim(0.80, 0.925)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9, fontweight="bold")
    ax.set_ylabel("Out-of-Time Val ROC-AUC", fontweight="bold")
    ax.set_title("ROC-AUC Progression (+0.0653 over Baseline)", pad=12)
    _clean_ax(ax, "y")
    for b, v in zip(bars, rocs):
        ax.text(b.get_x() + b.get_width()/2, v + 0.002, f"{v:.4f}", ha="center", fontweight="bold", fontsize=10)

    # Right: PR-AUC & F1
    ax = axes[1]
    prs = sub["PR_AUC"].to_numpy()
    f1s = sub["F1_Score"].to_numpy()
    w = 0.38
    b1 = ax.bar(x - w/2, prs, w, label="PR-AUC (Avg Precision)", color=BLUE)
    b2 = ax.bar(x + w/2, f1s, w, label="Max F1-Score (@ Opt Tau)", color=TEAL)
    ax.set_ylim(0.15, 0.63)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=9, fontweight="bold")
    ax.set_ylabel("Score (Out-of-Time Val)", fontweight="bold")
    ax.set_title("PR-AUC (+163.8%) & F1-Score (+56.8%) Progression", pad=12)
    _clean_ax(ax, "y")
    for b, v in zip(b1, prs):
        ax.text(b.get_x() + b.get_width()/2, v + 0.008, f"{v:.3f}", ha="center", fontweight="bold", fontsize=8.5, color=BLUE)
    for b, v in zip(b2, f1s):
        ax.text(b.get_x() + b.get_width()/2, v + 0.008, f"{v:.3f}", ha="center", fontweight="bold", fontsize=8.5, color=TEAL)
    ax.legend(loc="upper left", frameon=True)

    fig.suptitle("Ablation Benchmark: Pure Data Enrichment + Anti-Memorization DCN-ResNet", fontsize=15.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(ASSETS_DIR / "05_model_progression_benchmark.png", dpi=300)
    plt.close()


def fig_06_business_impact_confusion():
    print("[6/10] Building 06_business_impact_confusion.png...")
    df = pd.read_csv(OUTPUTS_DIR / "benchmark_enriched_results.csv")
    milestones = [
        ("Logistic Baseline\n(ROC: 0.8409)", df.iloc[0], AMBER),
        ("Old VPCA NN\n(ROC: 0.8875)", df.iloc[3], SLATE),
        ("Champion 4-DCN\n(ROC: 0.9062)", df.iloc[10], GREEN),
    ]

    fig = plt.figure(figsize=(15.0, 6.2), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.05], wspace=0.28)

    # Left: TP vs FP grouped operational trade-off
    ax0 = fig.add_subplot(gs[0])
    names = [m[0] for m in milestones]
    tps = [int(m[1]["TP"]) for m in milestones]
    fps = [int(m[1]["FP"]) for m in milestones]
    x = np.arange(len(names))
    w = 0.35

    b1 = ax0.bar(x - w/2, tps, w, label="Frauds Caught (TP - Higher Better)", color=TEAL)
    b2 = ax0.bar(x + w/2, fps, w, label="False Alarms (FP - Lower Better)", color=CORAL)
    ax0.set_xticks(x)
    ax0.set_xticklabels(names, fontweight="bold", fontsize=10)
    ax0.set_ylim(0, 4100)
    ax0.set_ylabel("Number of Validation Transactions", fontweight="bold")
    ax0.set_title("Operational Impact on 147,635 Val Transactions", pad=12)
    _clean_ax(ax0, "y")
    for b, v in zip(b1, tps):
        ax0.text(b.get_x() + b.get_width()/2, v + 70, f"{v:,}", ha="center", fontweight="bold", fontsize=11, color=TEAL)
    for b, v in zip(b2, fps):
        ax0.text(b.get_x() + b.get_width()/2, v + 70, f"{v:,}", ha="center", fontweight="bold", fontsize=11, color=CORAL)
    ax0.legend(loc="upper right", frameon=True)

    # Right: Precision / Recall / F1 Percentage Jump
    ax1 = fig.add_subplot(gs[1])
    precs = [m[1]["Precision"] * 100 for m in milestones]
    recs = [m[1]["Recall"] * 100 for m in milestones]
    f1s = [m[1]["F1_Score"] * 100 for m in milestones]
    w2 = 0.25
    b_p = ax1.bar(x - w2, precs, w2, label="Precision (%)", color=BLUE)
    b_r = ax1.bar(x, recs, w2, label="Recall (%)", color=PURPLE)
    b_f = ax1.bar(x + w2, f1s, w2, label="F1-Score (%)", color=GREEN)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontweight="bold", fontsize=10)
    ax1.set_ylim(0, 76)
    ax1.set_ylabel("Metric (%)", fontweight="bold")
    ax1.set_title("Precision Almost Doubled (34.3% -> 64.2%)", pad=12)
    _clean_ax(ax1, "y")
    for bars, col in [(b_p, BLUE), (b_r, PURPLE), (b_f, GREEN)]:
        for b in bars:
            v = b.get_height()
            ax1.text(b.get_x() + b.get_width()/2, v + 1.2, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=8.2, color=col)
    ax1.legend(loc="upper left", frameon=True)

    fig.suptitle("Business Value: +34.3% More Frauds Caught while Cutting False Alerts by 60.9%", fontsize=15.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(ASSETS_DIR / "06_business_impact_confusion.png", dpi=300)
    plt.close()


def fig_07_xai_pillar_importance():
    print("[7/10] Building 07_xai_pillar_importance.png...")
    df = pd.read_csv(OUTPUTS_DIR / "xai_pillar_importance.csv")
    df = df[df["Pillar"] != "Other"].sort_values("PR_AUC_Drop", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), dpi=300)

    # Left: PR-AUC Drop
    ax = axes[0]
    cols = [CORAL if v > 0.05 else BLUE if v > 0.02 else TEAL for v in df["PR_AUC_Drop"]]
    bars = ax.barh(df["Pillar"], df["PR_AUC_Drop"], color=cols, height=0.62)
    ax.set_xlim(0, max(df["PR_AUC_Drop"]) * 1.25)
    ax.set_xlabel("PR-AUC Drop When Pillar Permuted (Higher = More Crucial)", fontweight="bold")
    ax.set_title("A. PR-AUC Sensitivity by Pillar (N=147,635)", pad=12)
    _clean_ax(ax, "x")
    for b, (_, row) in zip(bars, df.iterrows()):
        v = row["PR_AUC_Drop"]
        pct = row["Relative_PR_Impact_Pct"]
        ax.text(v + 0.002, b.get_y() + b.get_height()/2, f"-{v:.4f} ({pct:.1f}%)", va="center", fontweight="bold", fontsize=9.5)

    # Right: ROC-AUC Drop
    ax = axes[1]
    df_r = df.sort_values("ROC_AUC_Drop", ascending=True)
    cols_r = [CORAL if v > 0.02 else BLUE if v > 0.01 else TEAL for v in df_r["ROC_AUC_Drop"]]
    bars_r = ax.barh(df_r["Pillar"], df_r["ROC_AUC_Drop"], color=cols_r, height=0.62)
    ax.set_xlim(0, max(df_r["ROC_AUC_Drop"]) * 1.30)
    ax.set_xlabel("ROC-AUC Drop When Pillar Permuted", fontweight="bold")
    ax.set_title("B. ROC-AUC Drop by Pillar (N=147,635)", pad=12)
    _clean_ax(ax, "x")
    for b, (_, row) in zip(bars_r, df_r.iterrows()):
        v = row["ROC_AUC_Drop"]
        ax.text(v + 0.0008, b.get_y() + b.get_height()/2, f"-{v:.4f} ({int(row['Num_Features'])} cols)", va="center", fontweight="bold", fontsize=9.5)

    fig.suptitle("XAI Global Validation: Which Feature Pillars Actually Drive the 0.9062 Ensemble?", fontsize=15.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94], w_pad=2.5)
    plt.savefig(ASSETS_DIR / "07_xai_pillar_importance.png", dpi=300)
    plt.close()


def fig_08_xai_shap_global_summary():
    print("[8/10] Building 08_xai_shap_global_summary.png...")
    summary = pd.read_csv(OUTPUTS_DIR / "xai_shap_summary.csv")
    bee = pd.read_csv(OUTPUTS_DIR / "xai_shap_beeswarm_data.csv")

    # Exclude residual coalition from Top-15 individual plot or keep cleanly labeled
    top_ind = summary[summary["feature"] != "Other_359_Features"].head(16).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.2), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.35]})

    pillar_colors = {
        "Causal Streaming Velocity": CORAL,
        "OOF Risk & Entity Profiles": PURPLE,
        "C-Count Ratios & Velocity": BLUE,
        "Clean V-PCA & Top-V": TEAL,
        "Missingness Topology": AMBER,
        "Hardware & OOV Parsers": SKY,
        "Card, Addr & Email Embeddings": GREEN,
        "Amt FX, Clock & M-Flags": "#EC4899",
        "D-TimeDeltas & Drift": SLATE,
    }

    # Left: Mean |SHAP| Bar Chart
    ax0 = axes[0]
    bar_cols = [pillar_colors.get(p, SLATE) for p in top_ind["pillar"]]
    bars = ax0.barh(top_ind["feature"], top_ind["mean_abs_shap"], color=bar_cols, height=0.65)
    ax0.set_xlim(0, top_ind["mean_abs_shap"].max() * 1.22)
    ax0.set_xlabel("Mean |SHAP Value| (Avg Impact on Fraud Prob)", fontweight="bold")
    ax0.set_title("A. Top-16 Global Mean |SHAP|", pad=12)
    _clean_ax(ax0, "x")
    for b, v in zip(bars, top_ind["mean_abs_shap"]):
        ax0.text(v + 0.0005, b.get_y() + b.get_height()/2, f"{v:.4f}", va="center", fontsize=9, fontweight="bold")

    # Legend for pillars
    used_pillars = list(dict.fromkeys(top_ind["pillar"].tolist()[::-1]))
    handles = [patches.Patch(color=pillar_colors.get(p, SLATE), label=p) for p in used_pillars]
    ax0.legend(handles=handles, loc="lower right", fontsize=8.5, frameon=True, title="Domain Pillar", title_fontsize=9)

    # Right: Beeswarm Scatter Plot
    ax1 = axes[1]
    rng = np.random.default_rng(42)
    cmap = plt.get_cmap("coolwarm")

    feats_order = top_ind["feature"].tolist()
    all_s_vals = []
    for row_i, feat in enumerate(feats_order):
        s_col = f"shap__{feat}"
        v_col = f"val__{feat}"
        sv = bee[s_col].to_numpy()
        fv = bee[v_col].to_numpy()
        all_s_vals.append(sv)

        # Normalize feature value robustly [5th..95th pct] for clean Blue -> Red coloring
        lo, hi = np.percentile(fv, 5), np.percentile(fv, 95)
        if hi > lo:
            norm_fv = np.clip((fv - lo) / (hi - lo), 0.0, 1.0)
        else:
            norm_fv = np.full_like(fv, 0.5)

        jitter = rng.normal(0.0, 0.13, size=len(sv))
        ax1.scatter(sv, np.full_like(sv, row_i, dtype=float) + jitter, c=norm_fv, cmap=cmap, s=16, alpha=0.82, edgecolors="none")

    ax1.axvline(0.0, color=NAVY, lw=1.2, linestyle="--")
    ax1.set_yticks(range(len(feats_order)))
    ax1.set_yticklabels(["" for _ in feats_order])
    ax1.set_xlabel("SHAP Value (Impact on Predicted Fraud Probability)", fontweight="bold")
    ax1.set_title("B. SHAP Beeswarm (Feature Value Impact)", pad=12)
    _clean_ax(ax1, "x")

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax1, fraction=0.035, pad=0.02)
    cbar.set_ticks([0.05, 0.95])
    cbar.set_ticklabels(["Low Value", "High Value"])
    cbar.ax.tick_params(labelsize=9.5)

    fig.suptitle("Game-Theoretic SHAP Attribution on 4-Model Champion Ensemble (N=240 Stratified Samples)", fontsize=15.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(ASSETS_DIR / "08_xai_shap_global_summary.png", dpi=300)
    plt.close()


def fig_09_xai_shap_waterfall_cases():
    print("[9/10] Building 09_xai_shap_waterfall_cases.png...")
    with open(OUTPUTS_DIR / "xai_case_studies.json", "r", encoding="utf-8") as f:
        cases = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.8), dpi=300)

    for idx, (ax, case) in enumerate(zip(axes, cases)):
        meta_raw = case["raw_metadata"]
        base_v = case["base_value"]
        pred_v = case["predicted_prob"]
        contribs = case["attributions"]

        # Top 10 contributors by magnitude + aggregate tiny remaining ones
        top_c = contribs[:10]
        rest_sum = sum(d["shap_value"] for d in contribs[10:])
        items = list(top_c) + ([{"feature": "Minor Signals", "shap_value": rest_sum}] if abs(rest_sum) > 1e-4 else [])
        # Sort bottom-to-top display (most important at top)
        items_plot = items[::-1]

        names = [d["feature"] for d in items_plot]
        vals = [d["shap_value"] for d in items_plot]

        # Compute cumulative left edges for true waterfall
        cum = base_v
        lefts = []
        # Walk in top-down order (items) or bottom-up (items_plot):
        # Standard bottom-up waterfall starts from Base at bottom -> reaches f(x) at top!
        cur = base_v
        colors = []
        for v in vals:
            if v >= 0:
                lefts.append(cur)
                colors.append(CORAL)
            else:
                lefts.append(cur + v)
                colors.append(BLUE)
            cur += v

        widths = [abs(v) for v in vals]
        y_pos = np.arange(len(names))
        ax.barh(y_pos, widths, left=lefts, color=colors, height=0.62, edgecolor="white", lw=0.6)

        ax.axvline(base_v, color=MUTED, linestyle=":", lw=1.4, label=f"E[f(X)]={base_v:.3f}")
        ax.axvline(pred_v, color=NAVY, linestyle="--", lw=1.6, label=f"f(x)={pred_v:.3f}")

        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=9, fontweight="bold")
        max_x = max(1.0, max(pred_v, base_v) + 0.08)
        min_x = min(0.0, min(lefts) - 0.05)
        ax.set_xlim(min_x, min(1.12, max(max(lefts[i] + widths[i] for i in range(len(vals))) + 0.16, 0.35)))
        ax.set_xlabel("Predicted Fraud Probability", fontweight="bold", fontsize=9.5)
        _clean_ax(ax, "x")

        for y_i, (l, w, v) in enumerate(zip(lefts, widths, vals)):
            sign = "+" if v >= 0 else ""
            txt_x = l + w + 0.014
            ax.text(txt_x, y_i, f"{sign}{v*100:.1f}%", va="center", fontsize=8.5, fontweight="bold",
                    color=CORAL if v >= 0 else BLUE,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.88))

        is_fraud_lbl = "TRUE FRAUD" if case["true_label"] == 1 else "TRUE LEGIT"
        badge_col = CORAL if case["true_label"] == 1 else GREEN
        tid = meta_raw["TransactionID"]
        amt = meta_raw["TransactionAmt"]
        amt_str = f"${amt:.3f}" if round(amt * 1000) % 10 != 0 else f"${amt:.2f}"
        prod = meta_raw["ProductCD"]
        dev_raw = str(meta_raw["DeviceInfo"])
        b_raw = str(meta_raw["id_31"])
        hw_label = dev_raw[:22] if dev_raw not in ("nan", "Missing", "None") else (b_raw[:22] if b_raw not in ("nan", "Missing", "None") else "No Identity Row")
        ax.set_title(
            f"Case {idx+1}: {is_fraud_lbl}\nID {tid} | {amt_str} ({prod}) | {hw_label}\nBase {base_v*100:.1f}% -> Pred {pred_v*100:.1f}%",
            fontsize=10.5, fontweight="bold", color=badge_col, pad=10
        )
        ax.legend(loc="lower right", fontsize=8, frameon=True)

    fig.suptitle("Local SHAP Waterfalls: Explaining Concrete Predictions on Validation Transactions", fontsize=15.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(ASSETS_DIR / "09_xai_shap_waterfall_cases.png", dpi=300)
    plt.close()


def fig_10_kaggle_generalization_card():
    print("[10/10] Building 10_kaggle_generalization_card.png...")
    fig, ax = plt.subplots(figsize=(13.5, 5.8), dpi=300)

    splits = [
        "Local Out-of-Time Val\n(Days 130-183 | N=147,635)",
        "Kaggle Public Test LB\n(Days 213-250 | 20% Test)",
        "Kaggle Private Test LB\n(Days 250-396 | 80% Future)"
    ]
    old_scores = [0.8875, 0.881700, 0.860766]
    new_scores = [0.9062, 0.901005, 0.874829]

    x = np.arange(len(splits))
    w = 0.34
    b1 = ax.bar(x - w/2, old_scores, w, label="Previous Best: Entity NN + VPCA (submission.csv)", color=SLATE)
    b2 = ax.bar(x + w/2, new_scores, w, label="Champion: Enriched + Anti-Mem 4-DCN Blend (submission_enriched.csv.gz)", color=GREEN)

    ax.set_ylim(0.83, 0.925)
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=11, fontweight="bold")
    ax.set_ylabel("ROC-AUC Score", fontweight="bold", fontsize=12)
    ax.set_title("Independent Generalization Audit: Local Val Gains Transfer 1:1 to Kaggle Test Sets", pad=16, fontsize=14.5)
    _clean_ax(ax, "y")

    for i, (bo, bn, vo, vn) in enumerate(zip(b1, b2, old_scores, new_scores)):
        ax.text(bo.get_x() + bo.get_width()/2, vo + 0.0018, f"{vo:.4f}", ha="center", fontweight="bold", fontsize=11, color=SLATE)
        ax.text(bn.get_x() + bn.get_width()/2, vn + 0.0018, f"{vn:.4f}\n(+{vn-vo:.4f})", ha="center", fontweight="bold", fontsize=11, color=GREEN)

    ax.axhline(0.90, color=BLUE, linestyle="--", lw=1.4, alpha=0.8)
    ax.text(2.42, 0.9008, "0.9000 ROC-AUC Milestone", ha="right", fontsize=9.5, fontweight="bold", color=BLUE)
    ax.legend(loc="upper right", frameon=True, fontsize=10.5)

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "10_kaggle_generalization_card.png", dpi=300)
    plt.close()


def fig_11_why_adjust_data_flow():
    print("[11/11] Building 11_why_adjust_data_flow.png...")
    fig, ax = plt.subplots(figsize=(15.0, 7.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 68)
    ax.axis("off")

    ax.text(50, 65.2, "Why Every Data Adjustment Was Essential for Deep Learning Generalization",
            ha="center", va="center", fontsize=16.5, fontweight="bold", color=NAVY)
    ax.text(50, 62.0, "Tracing Each Raw IEEE-CIS Failure Mode -> Structural Adjustment -> Verified Empirical Impact",
            ha="center", va="center", fontsize=11.5, color=MUTED)

    # Column Headers
    headers = [
        (16.5, "1. RAW DATA FAILURE MODE", CORAL, "#FFF1F2"),
        (50.0, "2. OUR ZERO-LEAKAGE ADJUSTMENT", BLUE, "#EFF6FF"),
        (83.5, "3. VERIFIED EMPIRICAL IMPACT", TEAL, "#F0FDFA"),
    ]
    for cx, label, ec, fc in headers:
        pill = FancyBboxPatch((cx - 14.5, 56.2), 29.0, 3.6,
                              boxstyle="round,pad=0.25,rounding_size=0.9", fc=fc, ec=ec, lw=1.4)
        ax.add_patch(pill)
        ax.text(cx, 58.0, label, ha="center", va="center", fontsize=10.5, fontweight="bold", color=ec)

    rows = [
        (
            "18 Numeric-Coded Entity IDs\n(card1-5, addr1-2, id_13..32)\nFalse numeric order breaks linear math",
            "Separated 49 Semantic Categoricals\n-> Entity Embedding Lookups\n+ Kept 8 Missingness Flags (NaN=Signal)",
            "+0.0447 Val ROC-AUC Lift\n(0.8409 Logistic -> 0.8856 Entity NN)\nZero fake integer distances",
            BLUE,
        ),
        (
            "339 Collinear V-Cols & Power Tails\nNaive PCA + heavy dollar skew hit\nexplosive Test |z| = 1,514.4",
            "15-Cluster Signed-Log1p V-PCA (75)\n+ Non-NaN RankGauss + Post-Scaler\n(Imputes 0.0 AFTER scaling, |z| <= 8.0)",
            "BatchNorm & Gradients Stabilized\nV-PCA drives 15.6% PR-AUC Share\nVal shift stabilized cleanly",
            TEAL,
        ),
        (
            "Software Version Drift Over Time\nChrome 63->70 & iOS 11->12 turned\n81.8% of Test id_31 into random OOV",
            "0%-OOV Browser / OS / Brand Parsers\n+ Frequency Threshold (min>=3 / 10)\nso __UNSEEN__ receives real gradients",
            "0.0% Family OOV on Future Test\n+0.0052 Val ROC on identical NN\nResists 1-year Kaggle Private drift",
            CORAL,
        ),
        (
            "Stateless Rows & 1.6M Rare IDs\nSingle rows miss burst retries;\ncompound IDs overfit in 2 epochs",
            "50 Causal [t-W, t) Velocity Signals\n+ TrainSplit 5-Fold OOF TE (m=25)\n+ Pruned card1_addr1/Pemail Embeddings",
            "-60% Model Size (11.1 -> 4.26 MB)\nSingle Anti-Mem DCN -> 0.9044 ROC\n4-DCN Blend -> 0.9062 Val / 0.9010 LB",
            PURPLE,
        ),
    ]

    row_y_centers = [48.0, 34.5, 21.0, 7.5]
    box_h = 10.6

    for y_c, (c1, c2, c3, accent) in zip(row_y_centers, rows):
        y0 = y_c - box_h / 2
        boxes = [
            (2.0, 29.0, c1, "#FFF1F2", CORAL, "#7F1D1D"),
            (35.5, 29.0, c2, "#EFF6FF", accent, NAVY),
            (69.0, 29.0, c3, "#ECFDF5", GREEN, "#065F46"),
        ]
        for bx, bw, txt, fc, ec, tc in boxes:
            patch = FancyBboxPatch((bx, y0), bw, box_h,
                                   boxstyle="round,pad=0.3,rounding_size=1.1", fc=fc, ec=ec, lw=1.6)
            ax.add_patch(patch)
            ax.text(bx + bw / 2, y_c, txt, ha="center", va="center",
                    fontsize=9.8, fontweight="bold", color=tc, linespacing=1.42)

        for ax1, ax2 in [(31.4, 35.1), (64.9, 68.6)]:
            ax.annotate("", xy=(ax2, y_c), xytext=(ax1, y_c),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.4", lw=2.2, color=accent))

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "11_why_adjust_data_flow.png", dpi=300)
    plt.close()


def build_all():
    fig_01_problem_challenge_drift()
    fig_02_domain_data_discoveries()
    fig_03_bugs_diagnosed_and_fixed()
    fig_04_architecture_dcn_resnet()
    fig_05_model_progression_benchmark()
    fig_06_business_impact_confusion()
    if (OUTPUTS_DIR / "xai_pillar_importance.csv").exists():
        fig_07_xai_pillar_importance()
        fig_08_xai_shap_global_summary()
        fig_09_xai_shap_waterfall_cases()
    else:
        print("[!] XAI CSVs not generated yet; run src/explainability_shap.py first for figs 07-09.")
    fig_10_kaggle_generalization_card()
    fig_11_why_adjust_data_flow()
    print(f"\n[SUCCESS] All 11 high-res presentation assets saved in: {ASSETS_DIR}")


if __name__ == "__main__":
    build_all()
