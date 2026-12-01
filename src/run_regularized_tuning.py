import sys
import os
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
mpl_dir = Path(__file__).resolve().parent.parent / "outputs" / ".matplotlib"
mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(mpl_dir)

import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import DATA_PROCESSED_DIR, OUTPUTS_DIR, SAVED_MODELS_DIR, FIGURES_DIR, RANDOM_SEED
from src.dataset import FastTensorBatchLoader
from src.models import TabularEntityEmbeddingNN, RegularizedDCNTabularNN
from src.losses import BinaryFocalLoss
from src.train import train_model, evaluate_epoch
from src.evaluate import evaluate_predictions


def build_decoupled_optimizer(model: nn.Module, lr: float = 6e-4, emb_wd: float = 2e-2, backbone_wd: float = 5e-4):
    emb_params = list(model.embeddings.parameters())
    emb_ids = {id(p) for p in emb_params}
    backbone_params = [p for p in model.parameters() if id(p) not in emb_ids]
    return torch.optim.AdamW([
        {"params": emb_params, "weight_decay": emb_wd},
        {"params": backbone_params, "weight_decay": backbone_wd}
    ], lr=lr)


def run_regularized_tuning():
    print("=" * 80)
    print("DS201 - ANTI-MEMORIZATION REGULARIZED DCN EXPERIMENTS (ENRICHED DATA)")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    with open(DATA_PROCESSED_DIR / "metadata_enriched.json", "r") as f:
        meta = json.load(f)

    df_train = pd.read_parquet(DATA_PROCESSED_DIR / "train_enriched.parquet")
    df_val = pd.read_parquet(DATA_PROCESSED_DIR / "val_enriched.parquet")

    all_cat_cols = meta["categorical_columns"]
    # Prune ultra-high-card redundant compound IDs that already have OOF TE + streaming velocity in num_cols
    pruned_cat_cols = [c for c in all_cat_cols if c not in ("card1_addr1_cat", "card1_Pemail_cat")]
    num_cols = meta["numerical_columns"]
    target_col = meta["target_column"]
    emb_info = meta["embedding_info"]
    y_val = df_val[target_col].to_numpy()

    print(f"Pruned redundant 1.6M compound emb weights -> using {len(pruned_cat_cols)} Cats + {len(num_cols)} Numerics")

    train_loader = FastTensorBatchLoader(df_train, pruned_cat_cols, num_cols, target_col, batch_size=2048, shuffle=True)
    val_loader = FastTensorBatchLoader(df_val, pruned_cat_cols, num_cols, target_col, batch_size=4096, shuffle=False)

    # -------------------------------------------------------------------------
    # Exp 9: Strongly Regularized DCN-ResNet (BCE + Entity-Token Dropout + Strong Emb WD)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("Experiment 9: Regularized DCN-ResNet (BCE, ColDrop=0.25, EmbWD=0.02, 62 Cats)")
    print("-" * 80)
    torch.manual_seed(RANDOM_SEED + 10)
    model_bce = RegularizedDCNTabularNN(
        embedding_info=emb_info,
        cat_cols=pruned_cat_cols,
        num_features=len(num_cols),
        cross_layers=2,
        cross_rank=64,
        hidden_dim=256,
        num_res_blocks=3,
        emb_dropout=0.30,
        col_dropout=0.25,
        dropout_rate=0.35
    ).to(device)

    crit_bce = nn.BCEWithLogitsLoss()
    opt_bce = build_decoupled_optimizer(model_bce, lr=6e-4, emb_wd=2e-2, backbone_wd=5e-4)
    sched_bce = torch.optim.lr_scheduler.CosineAnnealingLR(opt_bce, T_max=8, eta_min=1e-5)

    train_model(
        model=model_bce,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=crit_bce,
        optimizer=opt_bce,
        scheduler=sched_bce,
        max_epochs=8,
        patience=3,
        device=device,
        save_path=SAVED_MODELS_DIR / "dcn_reg_bce_enriched.pt"
    )
    _, _, _, p_reg_bce = evaluate_epoch(model_bce, val_loader, crit_bce, device)
    m_reg_bce = evaluate_predictions(y_val, p_reg_bce, save_dir=FIGURES_DIR, model_name="Reg_DCN_BCE_Enriched")
    opt_rb = m_reg_bce["optimal_metrics"]
    print(f"Exp 9 (Reg DCN BCE) -> Val ROC-AUC: {m_reg_bce['roc_auc']:.4f} | PR-AUC: {m_reg_bce['pr_auc']:.4f} | "
          f"F1: {opt_rb['f1_score']:.4f} (TP={opt_rb['tp']}, FP={opt_rb['fp']})")

    # -------------------------------------------------------------------------
    # Exp 10: Strongly Regularized DCN-ResNet (Balanced Focal a=0.50, g=1.5)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("Experiment 10: Regularized DCN-ResNet (Focal a=0.50, g=1.5, ColDrop=0.25, EmbWD=0.02)")
    print("-" * 80)
    torch.manual_seed(RANDOM_SEED + 11)
    model_foc = RegularizedDCNTabularNN(
        embedding_info=emb_info,
        cat_cols=pruned_cat_cols,
        num_features=len(num_cols),
        cross_layers=2,
        cross_rank=64,
        hidden_dim=256,
        num_res_blocks=3,
        emb_dropout=0.30,
        col_dropout=0.25,
        dropout_rate=0.35
    ).to(device)

    crit_foc = BinaryFocalLoss(alpha=0.50, gamma=1.5)
    opt_foc = build_decoupled_optimizer(model_foc, lr=6e-4, emb_wd=2e-2, backbone_wd=5e-4)
    sched_foc = torch.optim.lr_scheduler.CosineAnnealingLR(opt_foc, T_max=8, eta_min=1e-5)

    train_model(
        model=model_foc,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=crit_foc,
        optimizer=opt_foc,
        scheduler=sched_foc,
        max_epochs=8,
        patience=3,
        device=device,
        save_path=SAVED_MODELS_DIR / "dcn_reg_focal_enriched.pt"
    )
    _, _, _, p_reg_foc = evaluate_epoch(model_foc, val_loader, crit_foc, device)
    m_reg_foc = evaluate_predictions(y_val, p_reg_foc, save_dir=FIGURES_DIR, model_name="Reg_DCN_Focal_Enriched")
    opt_rf = m_reg_foc["optimal_metrics"]
    print(f"Exp 10 (Reg DCN Focal) -> Val ROC-AUC: {m_reg_foc['roc_auc']:.4f} | PR-AUC: {m_reg_foc['pr_auc']:.4f} | "
          f"F1: {opt_rf['f1_score']:.4f} (TP={opt_rf['tp']}, FP={opt_rf['fp']})")

    # -------------------------------------------------------------------------
    # Evaluate Updated Ensemble with Existing Models (64-cat DCNs + 62-cat Reg DCNs)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 80)
    print("Evaluating Deep Ensemble Across All Enriched Neural Models")
    print("-" * 80)
    full_val_loader = FastTensorBatchLoader(df_val, all_cat_cols, num_cols, target_col, batch_size=4096, shuffle=False)

    m_old_foc = RegularizedDCNTabularNN(
        embedding_info=emb_info, cat_cols=all_cat_cols, num_features=len(num_cols),
        cross_layers=2, cross_rank=64, hidden_dim=256, num_res_blocks=3, emb_dropout=0.20, dropout_rate=0.25
    ).to(device)
    m_old_foc.load_state_dict(torch.load(SAVED_MODELS_DIR / "dcn_focal_enriched.pt", map_location=device, weights_only=True))
    _, _, _, p_old_foc = evaluate_epoch(m_old_foc, full_val_loader, BinaryFocalLoss(0.25, 2.0), device)

    m_old_bce = RegularizedDCNTabularNN(
        embedding_info=emb_info, cat_cols=all_cat_cols, num_features=len(num_cols),
        cross_layers=2, cross_rank=64, hidden_dim=256, num_res_blocks=3, emb_dropout=0.20, dropout_rate=0.25
    ).to(device)
    m_old_bce.load_state_dict(torch.load(SAVED_MODELS_DIR / "dcn_bce_enriched.pt", map_location=device, weights_only=True))
    _, _, _, p_old_bce = evaluate_epoch(m_old_bce, full_val_loader, nn.BCEWithLogitsLoss(), device)

    ens_prob = 0.30 * p_reg_bce + 0.30 * p_reg_foc + 0.20 * p_old_foc + 0.20 * p_old_bce
    m_ens = evaluate_predictions(y_val, ens_prob, save_dir=FIGURES_DIR, model_name="Deep_Ensemble_V2_Enriched")
    opt_ens = m_ens["optimal_metrics"]
    print(f"V2 Ensemble (4 Neural Models) -> Val ROC-AUC: {m_ens['roc_auc']:.4f} | PR-AUC: {m_ens['pr_auc']:.4f} | "
          f"F1: {opt_ens['f1_score']:.4f} | Prec: {opt_ens['precision']:.4f} | Rec: {opt_ens['recall']:.4f} | "
          f"TP={opt_ens['tp']}, FP={opt_ens['fp']}")

    # Append cleanly to benchmark_enriched_results.csv (replacing previous Deep Ensemble row cleanly or keeping both)
    res_path = OUTPUTS_DIR / "benchmark_enriched_results.csv"
    df_res = pd.read_csv(res_path) if res_path.exists() else pd.DataFrame()

    new_rows = [
        {
            "Model": "Anti-Mem DCN-ResNet (ColDrop)",
            "Feature_Space": f"{len(pruned_cat_cols)} Cats + Enriched ({len(num_cols)} Num)",
            "Loss_Function": "BCE (ColDrop=0.25, EmbWD=0.02)",
            "ROC_AUC": round(m_reg_bce["roc_auc"], 4),
            "PR_AUC": round(m_reg_bce["pr_auc"], 4),
            "F1_Score": round(opt_rb["f1_score"], 4),
            "Precision": round(opt_rb["precision"], 4),
            "Recall": round(opt_rb["recall"], 4),
            "TP": opt_rb["tp"], "FP": opt_rb["fp"], "FN": opt_rb["fn"], "TN": opt_rb["tn"],
            "Optimal_Threshold": round(m_reg_bce["optimal_threshold"], 4)
        },
        {
            "Model": "Anti-Mem DCN-ResNet (ColDrop)",
            "Feature_Space": f"{len(pruned_cat_cols)} Cats + Enriched ({len(num_cols)} Num)",
            "Loss_Function": "Focal (a=0.5, g=1.5, EmbWD=0.02)",
            "ROC_AUC": round(m_reg_foc["roc_auc"], 4),
            "PR_AUC": round(m_reg_foc["pr_auc"], 4),
            "F1_Score": round(opt_rf["f1_score"], 4),
            "Precision": round(opt_rf["precision"], 4),
            "Recall": round(opt_rf["recall"], 4),
            "TP": opt_rf["tp"], "FP": opt_rf["fp"], "FN": opt_rf["fn"], "TN": opt_rf["tn"],
            "Optimal_Threshold": round(m_reg_foc["optimal_threshold"], 4)
        },
        {
            "Model": "Deep Ensemble (4 DCN-ResNet Variants)",
            "Feature_Space": f"Enriched Feature Space ({len(num_cols)} Num)",
            "Loss_Function": "Multi-Objective Blend (BCE + Focal)",
            "ROC_AUC": round(m_ens["roc_auc"], 4),
            "PR_AUC": round(m_ens["pr_auc"], 4),
            "F1_Score": round(opt_ens["f1_score"], 4),
            "Precision": round(opt_ens["precision"], 4),
            "Recall": round(opt_ens["recall"], 4),
            "TP": opt_ens["tp"], "FP": opt_ens["fp"], "FN": opt_ens["fn"], "TN": opt_ens["tn"],
            "Optimal_Threshold": round(m_ens["optimal_threshold"], 4)
        }
    ]
    df_final = pd.concat([df_res, pd.DataFrame(new_rows)], ignore_index=True)
    df_final.to_csv(res_path, index=False)
    with open(OUTPUTS_DIR / "benchmark_enriched_table.tex", "w") as f:
        f.write(df_final.to_latex(index=False))

    print("\n" + "=" * 80)
    print("FULL BENCHMARK SUMMARY TABLE")
    print("=" * 80)
    print(df_final.to_string(index=False))


if __name__ == "__main__":
    run_regularized_tuning()
