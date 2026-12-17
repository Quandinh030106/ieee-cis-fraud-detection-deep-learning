import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import DATA_PROCESSED_DIR, SAVED_MODELS_DIR, OUTPUTS_DIR, ID_COL, TARGET_COL
from src.models import TabularEntityEmbeddingNN, RegularizedDCNTabularNN
from src.dataset import FastTensorBatchLoader


def _predict_probs(model: torch.nn.Module, loader: FastTensorBatchLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for cat_x, num_x, _ in loader:
            logits = model(cat_x.to(device), num_x.to(device)).view(-1)
            preds.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(preds).astype(np.float32)


def generate_enriched_submission(
    mode: str = "best",
    output_filename: str = "submission_enriched.csv"
):
    """
    Generate Kaggle submission from preprocessed test_enriched.parquet.
    Modes:
      - 'best' / 'v2_ensemble': 4-DCN-ResNet Multi-Objective Blend (0.9062 Val ROC-AUC, 0.5473 PR-AUC)
      - 'best_single': Anti-Mem DCN-ResNet BCE (0.9044 Val ROC-AUC)
      - 'best_dcn_focal': 64-cat Regularized DCN-ResNet Focal (0.5401 Val PR-AUC)
    """
    print("=" * 80)
    print("IEEE-CIS FRAUD DETECTION - ENRICHED KAGGLE SUBMISSION GENERATOR")
    print("=" * 80)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(DATA_PROCESSED_DIR / "metadata_enriched.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    all_cat_cols = meta["categorical_columns"]
    pruned_cat_cols = [c for c in all_cat_cols if c not in ("card1_addr1_cat", "card1_Pemail_cat")]
    num_cols = meta["numerical_columns"]
    emb_info = meta["embedding_info"]

    print(f"[*] Loading test_enriched.parquet ({len(all_cat_cols)} cats, {len(num_cols)} nums)...")
    t0 = time.time()
    test_table = pq.read_table(DATA_PROCESSED_DIR / "test_enriched.parquet", columns=[ID_COL] + all_cat_cols + num_cols)
    df_test = test_table.to_pandas()
    test_ids = df_test[ID_COL].to_numpy()
    print(f"    Loaded {len(df_test):,} test rows in {time.time() - t0:.2f}s")

    ckpt_reg_bce = SAVED_MODELS_DIR / "dcn_reg_bce_enriched.pt"
    ckpt_reg_foc = SAVED_MODELS_DIR / "dcn_reg_focal_enriched.pt"
    ckpt_old_foc = SAVED_MODELS_DIR / "dcn_focal_enriched.pt"
    ckpt_old_bce = SAVED_MODELS_DIR / "dcn_bce_enriched.pt"

    if mode == "best":
        if all(p.exists() for p in (ckpt_reg_bce, ckpt_reg_foc, ckpt_old_foc, ckpt_old_bce)):
            mode = "v2_ensemble"
        elif ckpt_reg_bce.exists():
            mode = "best_single"
        else:
            mode = "best_dcn_focal"

    print(f"[*] Selected Inference Mode: {mode}")

    def _run_dcn(ckpt_path: Path, cats: list) -> np.ndarray:
        loader = FastTensorBatchLoader(df_test, cats, num_cols, target_col=None, batch_size=4096, shuffle=False)
        m = RegularizedDCNTabularNN(
            embedding_info=emb_info,
            cat_cols=cats,
            num_features=len(num_cols),
            cross_layers=2,
            cross_rank=64,
            hidden_dim=256,
            num_res_blocks=3,
            emb_dropout=0.20,
            dropout_rate=0.25
        ).to(device)
        m.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        return _predict_probs(m, loader, device)

    if mode == "best_single":
        all_probs = _run_dcn(ckpt_reg_bce, pruned_cat_cols)
    elif mode == "best_dcn_focal":
        all_probs = _run_dcn(ckpt_old_foc, all_cat_cols)
    elif mode == "v2_ensemble":
        p_rb = _run_dcn(ckpt_reg_bce, pruned_cat_cols)
        p_rf = _run_dcn(ckpt_reg_foc, pruned_cat_cols)
        p_of = _run_dcn(ckpt_old_foc, all_cat_cols)
        p_ob = _run_dcn(ckpt_old_bce, all_cat_cols)
        all_probs = (0.30 * p_rb + 0.30 * p_rf + 0.20 * p_of + 0.20 * p_ob).astype(np.float32)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    sub_df = pd.DataFrame({ID_COL: test_ids, TARGET_COL: all_probs})
    assert len(sub_df) == 506691, f"Expected 506,691 rows, got {len(sub_df)}"
    assert not sub_df[TARGET_COL].isna().any(), "Submission contains NaN values!"

    print("\n" + "=" * 80)
    print("ENRICHED SUBMISSION PREDICTION SUMMARY")
    print("=" * 80)
    print(f"Total Transactions: {len(sub_df):,}")
    print(f"Min Probability:    {sub_df[TARGET_COL].min():.6f}")
    print(f"Max Probability:    {sub_df[TARGET_COL].max():.6f}")
    print(f"Mean Probability:   {sub_df[TARGET_COL].mean():.6f}")
    print(f"Median Probability: {sub_df[TARGET_COL].median():.6f}")
    print(f"Tx > 0.3167 (Opt Tau): {int((sub_df[TARGET_COL] > 0.3167).sum()):,} ({(sub_df[TARGET_COL] > 0.3167).mean()*100:.2f}%)")
    print("=" * 80)

    out_csv = OUTPUTS_DIR / output_filename
    out_gz = OUTPUTS_DIR / f"{output_filename}.gz"
    sub_df.to_csv(out_csv, index=False)
    sub_df.to_csv(out_gz, index=False, compression="gzip")
    print(f"[*] Saved CSV: {out_csv} ({out_csv.stat().st_size / (1024*1024):.2f} MB)")
    print(f"[*] Saved GZ:  {out_gz} ({out_gz.stat().st_size / (1024*1024):.2f} MB)")
    return sub_df


if __name__ == "__main__":
    generate_enriched_submission()
