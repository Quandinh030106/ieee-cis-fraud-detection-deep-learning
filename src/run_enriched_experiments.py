import sys
import os
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
mpl_dir = Path(__file__).resolve().parent.parent / "outputs" / ".matplotlib"
mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(mpl_dir)

import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    DATA_PROCESSED_DIR,
    OUTPUTS_DIR,
    SAVED_MODELS_DIR,
    FIGURES_DIR,
    RANDOM_SEED,
    FOCAL_ALPHA,
    FOCAL_GAMMA
)
from src.dataset import FastTensorBatchLoader
from src.models import TabularEntityEmbeddingNN, RegularizedDCNTabularNN
from src.losses import BinaryFocalLoss
from src.train import train_model, evaluate_epoch
from src.evaluate import evaluate_predictions


def _record_result(model_name, feature_space, loss_name, metrics, opt):
    return {
        "Model": model_name,
        "Feature_Space": feature_space,
        "Loss_Function": loss_name,
        "ROC_AUC": round(metrics["roc_auc"], 4),
        "PR_AUC": round(metrics["pr_auc"], 4),
        "F1_Score": round(opt["f1_score"], 4),
        "Precision": round(opt["precision"], 4),
        "Recall": round(opt["recall"], 4),
        "TP": opt["tp"],
        "FP": opt["fp"],
        "FN": opt["fn"],
        "TN": opt["tn"],
        "Optimal_Threshold": round(metrics["optimal_threshold"], 4)
    }


def run_enriched_benchmarks():
    print("=" * 80)
    print("DS201 FRAUD DETECTION - ENRICHED DATA & REGULARIZED DCN ABLATION BENCHMARKS")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Compute Device: {device}")
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # 1. Load Enriched Datasets & Metadata
    print("\n[Step 1] Loading enriched datasets and metadata...")
    with open(DATA_PROCESSED_DIR / "metadata_enriched.json", "r") as f:
        meta = json.load(f)

    df_train = pd.read_parquet(DATA_PROCESSED_DIR / "train_enriched.parquet")
    df_val = pd.read_parquet(DATA_PROCESSED_DIR / "val_enriched.parquet")

    cat_cols = meta["categorical_columns"]
    num_cols = meta["numerical_columns"]
    target_col = meta["target_column"]
    emb_info = meta["embedding_info"]
    y_val = df_val[target_col].to_numpy()

    print(f"Data Loaded: Train = {len(df_train):,} | Val = {len(df_val):,}")
    print(f"Enriched Features: {len(cat_cols)} Categoricals ({sum(v['embedding_dim'] for v in emb_info.values())} emb dims), {len(num_cols)} Numerics")

    BATCH_SIZE_FAST = 2048
    train_loader = FastTensorBatchLoader(df_train, cat_cols, num_cols, target_col, batch_size=BATCH_SIZE_FAST, shuffle=True)
    val_loader = FastTensorBatchLoader(df_val, cat_cols, num_cols, target_col, batch_size=4096, shuffle=False)

    # Load baseline benchmark rows if present for side-by-side comparison
    results_list = []
    base_csv = OUTPUTS_DIR / "benchmark_results.csv"
    if base_csv.exists():
        results_list.extend(pd.read_csv(base_csv).to_dict(orient="records"))

    criterion_focal = BinaryFocalLoss(alpha=FOCAL_ALPHA, gamma=FOCAL_GAMMA)
    criterion_bce = nn.BCEWithLogitsLoss()

    # -------------------------------------------------------------------------
    # Exp A: Controlled Pure Data Ablation (EXACT original NN architecture & Focal Loss)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("Experiment 5 (Ablation A): Exact Original Entity-Embedding NN on ENRICHED Data")
    print("-" * 80)
    torch.manual_seed(RANDOM_SEED)
    model_a = TabularEntityEmbeddingNN(
        embedding_info=emb_info,
        cat_cols=cat_cols,
        num_features=len(num_cols),
        hidden_dims=[256, 128, 64],
        dropout_rate=0.25,
        use_residual=True
    ).to(device)
    opt_a = torch.optim.AdamW(model_a.parameters(), lr=1e-3, weight_decay=1e-4)
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=8, eta_min=1e-5)

    train_model(
        model=model_a,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion_focal,
        optimizer=opt_a,
        scheduler=sched_a,
        max_epochs=8,
        patience=3,
        device=device,
        save_path=SAVED_MODELS_DIR / "nn_focal_enriched.pt"
    )
    _, _, _, val_probs_a = evaluate_epoch(model_a, val_loader, criterion_focal, device)
    metrics_a = evaluate_predictions(y_val, val_probs_a, save_dir=FIGURES_DIR, model_name="Deep_Entity_NN_Focal_Enriched")
    opt_ma = metrics_a["optimal_metrics"]
    print(f"Entity NN (Focal Enriched) -> Val ROC-AUC: {metrics_a['roc_auc']:.4f} | PR-AUC: {metrics_a['pr_auc']:.4f}")
    print(f"  -> Opt Threshold: {metrics_a['optimal_threshold']:.4f} | F1: {opt_ma['f1_score']:.4f} | Prec: {opt_ma['precision']:.4f} | Rec: {opt_ma['recall']:.4f}")
    print(f"  -> Confusion Matrix: TP={opt_ma['tp']}, FP={opt_ma['fp']}, FN={opt_ma['fn']}, TN={opt_ma['tn']}")
    results_list.append(_record_result(
        "Tabular Entity-Embedding NN",
        f"{len(cat_cols)} Cats + Enriched ({len(num_cols)} Num)",
        f"Focal Loss (a={FOCAL_ALPHA}, g={FOCAL_GAMMA})",
        metrics_a, opt_ma
    ))

    # -------------------------------------------------------------------------
    # Exp B: Regularized DCN-v2 + Embedding Dropout (Focal Loss on Enriched Data)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("Experiment 6 (Ablation B): Regularized DCN-v2 + ResNet + EmbDrop (Focal, Enriched)")
    print("-" * 80)
    torch.manual_seed(RANDOM_SEED + 1)
    model_b = RegularizedDCNTabularNN(
        embedding_info=emb_info,
        cat_cols=cat_cols,
        num_features=len(num_cols),
        cross_layers=2,
        cross_rank=64,
        hidden_dim=256,
        num_res_blocks=3,
        emb_dropout=0.20,
        dropout_rate=0.25
    ).to(device)
    opt_b = torch.optim.AdamW(model_b.parameters(), lr=1e-3, weight_decay=3e-4)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=10, eta_min=1e-5)

    train_model(
        model=model_b,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion_focal,
        optimizer=opt_b,
        scheduler=sched_b,
        max_epochs=10,
        patience=3,
        device=device,
        save_path=SAVED_MODELS_DIR / "dcn_focal_enriched.pt"
    )
    _, _, _, val_probs_b = evaluate_epoch(model_b, val_loader, criterion_focal, device)
    metrics_b = evaluate_predictions(y_val, val_probs_b, save_dir=FIGURES_DIR, model_name="Regularized_DCN_Focal_Enriched")
    opt_mb = metrics_b["optimal_metrics"]
    print(f"Reg DCN-ResNet (Focal Enriched) -> Val ROC-AUC: {metrics_b['roc_auc']:.4f} | PR-AUC: {metrics_b['pr_auc']:.4f}")
    print(f"  -> Opt Threshold: {metrics_b['optimal_threshold']:.4f} | F1: {opt_mb['f1_score']:.4f} | Prec: {opt_mb['precision']:.4f} | Rec: {opt_mb['recall']:.4f}")
    print(f"  -> Confusion Matrix: TP={opt_mb['tp']}, FP={opt_mb['fp']}, FN={opt_mb['fn']}, TN={opt_mb['tn']}")
    results_list.append(_record_result(
        "Regularized DCN-ResNet (EmbDrop)",
        f"{len(cat_cols)} Cats + Enriched ({len(num_cols)} Num)",
        f"Focal Loss (a={FOCAL_ALPHA}, g={FOCAL_GAMMA})",
        metrics_b, opt_mb
    ))

    # -------------------------------------------------------------------------
    # Exp C: Regularized DCN-v2 + Standard Maximum-Likelihood BCE (Uncalibrated check)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("Experiment 7 (Ablation C): Regularized DCN-v2 + ResNet + EmbDrop (BCE, Enriched)")
    print("-" * 80)
    torch.manual_seed(RANDOM_SEED + 2)
    model_c = RegularizedDCNTabularNN(
        embedding_info=emb_info,
        cat_cols=cat_cols,
        num_features=len(num_cols),
        cross_layers=2,
        cross_rank=64,
        hidden_dim=256,
        num_res_blocks=3,
        emb_dropout=0.20,
        dropout_rate=0.25
    ).to(device)
    opt_c = torch.optim.AdamW(model_c.parameters(), lr=1e-3, weight_decay=3e-4)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=10, eta_min=1e-5)

    train_model(
        model=model_c,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion_bce,
        optimizer=opt_c,
        scheduler=sched_c,
        max_epochs=10,
        patience=3,
        device=device,
        save_path=SAVED_MODELS_DIR / "dcn_bce_enriched.pt"
    )
    _, _, _, val_probs_c = evaluate_epoch(model_c, val_loader, criterion_bce, device)
    metrics_c = evaluate_predictions(y_val, val_probs_c, save_dir=FIGURES_DIR, model_name="Regularized_DCN_BCE_Enriched")
    opt_mc = metrics_c["optimal_metrics"]
    print(f"Reg DCN-ResNet (BCE Enriched) -> Val ROC-AUC: {metrics_c['roc_auc']:.4f} | PR-AUC: {metrics_c['pr_auc']:.4f}")
    print(f"  -> Opt Threshold: {metrics_c['optimal_threshold']:.4f} | F1: {opt_mc['f1_score']:.4f} | Prec: {opt_mc['precision']:.4f} | Rec: {opt_mc['recall']:.4f}")
    print(f"  -> Confusion Matrix: TP={opt_mc['tp']}, FP={opt_mc['fp']}, FN={opt_mc['fn']}, TN={opt_mc['tn']}")
    results_list.append(_record_result(
        "Regularized DCN-ResNet (EmbDrop)",
        f"{len(cat_cols)} Cats + Enriched ({len(num_cols)} Num)",
        "Binary Cross-Entropy (Natural Prior)",
        metrics_c, opt_mc
    ))

    # -------------------------------------------------------------------------
    # Exp D: Pure Deep Learning Rank-Blend Ensemble (EntityNN + DCN Focal + DCN BCE)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("Experiment 8: Multi-Architecture Deep Learning Ensemble (Enriched Data)")
    print("-" * 80)
    # Rank-averaging combines differently calibrated Focal and BCE probabilities cleanly for ROC-AUC & PR-AUC,
    # while rank-normalized probability preserves calibrated ranking. Also evaluate weighted probability blend.
    rank_a = pd.Series(val_probs_a).rank(pct=True).to_numpy()
    rank_b = pd.Series(val_probs_b).rank(pct=True).to_numpy()
    rank_c = pd.Series(val_probs_c).rank(pct=True).to_numpy()
    ens_prob_avg = 0.25 * val_probs_a + 0.35 * val_probs_b + 0.40 * val_probs_c

    metrics_ens = evaluate_predictions(y_val, ens_prob_avg, save_dir=FIGURES_DIR, model_name="Deep_Ensemble_Enriched")
    opt_mens = metrics_ens["optimal_metrics"]
    print(f"Deep Ensemble (Prob Avg) -> Val ROC-AUC: {metrics_ens['roc_auc']:.4f} | PR-AUC: {metrics_ens['pr_auc']:.4f}")
    print(f"  -> Opt Threshold: {metrics_ens['optimal_threshold']:.4f} | F1: {opt_mens['f1_score']:.4f} | Prec: {opt_mens['precision']:.4f} | Rec: {opt_mens['recall']:.4f}")
    print(f"  -> Confusion Matrix: TP={opt_mens['tp']}, FP={opt_mens['fp']}, FN={opt_mens['fn']}, TN={opt_mens['tn']}")

    ens_rank = 0.25 * rank_a + 0.35 * rank_b + 0.40 * rank_c
    from sklearn.metrics import roc_auc_score, average_precision_score
    print(f"Deep Ensemble (Rank Avg) -> Val ROC-AUC: {roc_auc_score(y_val, ens_rank):.4f} | PR-AUC: {average_precision_score(y_val, ens_rank):.4f}")

    results_list.append(_record_result(
        "Deep Ensemble (EntityNN + DCN-ResNet)",
        f"{len(cat_cols)} Cats + Enriched ({len(num_cols)} Num)",
        "Probability Blend (Focal + BCE)",
        metrics_ens, opt_mens
    ))

    # Save Unified Benchmark Table
    res_df = pd.DataFrame(results_list)
    csv_out = OUTPUTS_DIR / "benchmark_enriched_results.csv"
    res_df.to_csv(csv_out, index=False)

    tex_out = OUTPUTS_DIR / "benchmark_enriched_table.tex"
    with open(tex_out, "w") as f:
        f.write(res_df.to_latex(index=False))

    print("\n" + "=" * 80)
    print("UNIFIED BENCHMARK TABLE (BASELINE vs ENRICHED DEEP LEARNING)")
    print("=" * 80)
    print(res_df.to_string(index=False))
    print(f"\nSaved unified comparison table to {csv_out}")


if __name__ == "__main__":
    run_enriched_benchmarks()
