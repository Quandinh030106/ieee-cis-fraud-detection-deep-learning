import sys
sys.stdout.reconfigure(line_buffering=True)
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer, StandardScaler

# Ensure parent directory is on sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import (
    TRAIN_TRANS_PATH,
    TRAIN_IDENT_PATH,
    TEST_TRANS_PATH,
    TEST_IDENT_PATH,
    DATA_PROCESSED_DIR,
    OUTPUTS_DIR,
    ALL_CATEGORICAL_FEATURES,
    TRANSACTION_AMT,
    C_COLS,
    D_COLS,
    DIST_COLS,
    ID_NUM_COLS,
    V_COLS,
    TARGET_COL,
    ID_COL,
    TIME_COL,
    TRAIN_VAL_SPLIT_DT,
    calc_embedding_dim,
    RANDOM_SEED
)
from src.feature_engineering import (
    extract_row_level_features,
    extract_causal_streaming_features,
    fit_train_entity_profiles,
    transform_train_entity_profiles,
    fit_clean_v_pipeline,
    transform_clean_v_pipeline,
    fit_transform_oof_target_encoding,
    transform_target_encoding
)


HIGH_DRIFT_VERSION_CATS = {"id_30", "id_31"}
SKEWED_BASE_COLS = [TRANSACTION_AMT] + C_COLS + D_COLS + DIST_COLS + ["id_02"]


def build_enriched_categorical_encoders(
    train_cat_df: pd.DataFrame,
    cat_cols: List[str]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Fit categorical encoders strictly on TrainSplit.
    Uses frequency thresholding on high-cardinality/versioned attributes so rare singletons
    collapse to __UNSEEN__, ensuring __UNSEEN__ receives real gradient updates during training.
    """
    encoders = {}
    embedding_info = {}

    for col in cat_cols:
        series = train_cat_df[col].fillna("Missing").astype(str)
        vc = series.value_counts()
        n_raw_uniq = len(vc)

        if col in HIGH_DRIFT_VERSION_CATS:
            min_freq = 10
        elif n_raw_uniq > 30:
            min_freq = 3
        else:
            min_freq = 1

        kept_vals = sorted([val for val, cnt in vc.items() if cnt >= min_freq and val != "Missing"])
        vocab = ["Missing"] + kept_vals

        val_to_idx = {val: idx for idx, val in enumerate(vocab)}
        unseen_idx = len(vocab)
        num_classes = unseen_idx + 1
        emb_dim = calc_embedding_dim(num_classes)

        encoders[col] = {
            "val_to_idx": val_to_idx,
            "unseen_idx": unseen_idx,
            "num_classes": num_classes,
            "embedding_dim": emb_dim,
            "min_freq": min_freq,
            "raw_cardinality": int(n_raw_uniq)
        }
        embedding_info[col] = {
            "num_classes": int(num_classes),
            "embedding_dim": int(emb_dim)
        }

    return encoders, embedding_info


def transform_enriched_categoricals(
    df: pd.DataFrame,
    encoders: Dict[str, Any],
    cat_cols: List[str]
) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in cat_cols:
        enc = encoders[col]
        series = df[col].fillna("Missing").astype(str)
        out[col] = series.map(enc["val_to_idx"]).fillna(enc["unseen_idx"]).astype(np.int32)
    return out


def prepare_base_continuous(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare base continuous features preserving NaNs (no blind median fill before RankGauss)."""
    out = pd.DataFrame(index=df.index)
    out[TRANSACTION_AMT] = np.log1p(np.maximum(df[TRANSACTION_AMT].to_numpy(dtype=np.float64), 0.0)).astype(np.float32)

    for col in C_COLS:
        if col in df.columns:
            out[col] = np.log1p(np.maximum(df[col].to_numpy(dtype=np.float64), 0.0)).astype(np.float32)

    for col in D_COLS:
        if col in df.columns:
            # Keep D positive scale (clock drift <0 clipped to 0), preserve NaN!
            arr = df[col].to_numpy(dtype=np.float64)
            out[col] = np.where(np.isnan(arr), np.nan, np.log1p(np.maximum(arr, 0.0))).astype(np.float32)

    for col in DIST_COLS:
        if col in df.columns:
            arr = df[col].to_numpy(dtype=np.float64)
            out[col] = np.where(np.isnan(arr), np.nan, np.log1p(np.maximum(arr, 0.0))).astype(np.float32)

    for col in ID_NUM_COLS:
        if col in df.columns:
            arr = df[col].to_numpy(dtype=np.float64)
            if col == "id_02":
                out[col] = np.where(np.isnan(arr), np.nan, np.log1p(np.maximum(arr, 0.0))).astype(np.float32)
            else:
                out[col] = arr.astype(np.float32)

    return out


def process_and_export_enriched():
    t_start = time.time()
    print("=" * 80)
    print("DS201 ENRICHED ZERO-LEAKAGE DATA PREPROCESSING PIPELINE")
    print("=" * 80)

    v_cfg_path = OUTPUTS_DIR / "v_cluster_config.json"
    if not v_cfg_path.exists():
        raise FileNotFoundError(f"Missing {v_cfg_path}. Run eda/04_data_mining_contrast.py first.")
    with open(v_cfg_path, "r") as f:
        v_cluster_config = json.load(f)

    # 1. Compute Causal Streaming Features First (Minimal columns only -> fast & low RAM)
    print("\n[1/6] Loading streaming identity keys from Train & Test for causal velocity features...")
    stream_t_cols = [ID_COL, TIME_COL, TRANSACTION_AMT, "card1", "addr1", "D1", "P_emaildomain"]
    stream_i_cols = [ID_COL, "DeviceInfo", "id_33", "id_19", "id_20", "id_31"]

    tr_s = pd.merge(
        pd.read_csv(TRAIN_TRANS_PATH, usecols=stream_t_cols),
        pd.read_csv(TRAIN_IDENT_PATH, usecols=stream_i_cols),
        on=ID_COL, how="left"
    )
    te_i_df = pd.read_csv(TEST_IDENT_PATH)
    te_i_df = te_i_df.rename(columns={c: c.replace("-", "_") for c in te_i_df.columns if "-" in c})
    te_s = pd.merge(
        pd.read_csv(TEST_TRANS_PATH, usecols=stream_t_cols),
        te_i_df[stream_i_cols],
        on=ID_COL, how="left"
    )
    del te_i_df

    combined_s = pd.concat([tr_s, te_s], ignore_index=True)
    combined_s = combined_s.sort_values([TIME_COL, ID_COL]).reset_index(drop=True)
    del tr_s, te_s
    gc.collect()

    t_c = time.time()
    causal_feats, causal_no_q = extract_causal_streaming_features(combined_s)
    causal_feats[ID_COL] = combined_s[ID_COL].to_numpy()
    causal_feats = causal_feats.set_index(ID_COL)
    print(f"    Computed {causal_feats.shape[1]} causal velocity/diversity features in {time.time() - t_c:.2f}s")
    del combined_s
    gc.collect()

    # 2. Load Full Raw Train Dataset & Partition Chronologically
    print("\n[2/6] Loading full raw train dataset and extracting row-level signals...")
    df_tr_t = pd.read_csv(TRAIN_TRANS_PATH)
    df_tr_i = pd.read_csv(TRAIN_IDENT_PATH)
    raw_trans_cols = [c for c in df_tr_t.columns if c not in (ID_COL, TARGET_COL, TIME_COL)]
    raw_ident_cols = [c for c in df_tr_i.columns if c != ID_COL]

    df_train_full = pd.merge(df_tr_t, df_tr_i, on=ID_COL, how="left")
    del df_tr_t, df_tr_i
    gc.collect()

    is_train_split = df_train_full[TIME_COL] < TRAIN_VAL_SPLIT_DT
    tr_idx = df_train_full.index[is_train_split]
    va_idx = df_train_full.index[~is_train_split]
    train_split_raw = df_train_full.loc[tr_idx]

    print(f"    Chronological Split -> Train: {len(tr_idx):,} | Val: {len(va_idx):,}")

    # 3. Fit Stateful Transformers STRICTLY on TrainSplit
    print("\n[3/6] Fitting entity profiles, clean V-PCA, categorical encoders, and RankGauss (TrainSplit only)...")
    entity_profiles = fit_train_entity_profiles(train_split_raw)
    v_artifacts = fit_clean_v_pipeline(train_split_raw, v_cluster_config, V_COLS, top_k_raw_v=20, seed=RANDOM_SEED)
    print(f"    Top-20 TrainSplit KS V-features: {v_artifacts['top_raw_v'][:10]}...")
    print(f"    Distinct V-cluster missing flags: {[f for f, _ in v_artifacts['na_flag_reps']]}")

    # Extract features for Train+Val
    tr_row_cat, tr_row_num, row_no_q = extract_row_level_features(
        df_train_full, raw_trans_cols, raw_ident_cols, V_COLS
    )
    tr_raw_cat = df_train_full[ALL_CATEGORICAL_FEATURES].copy()
    tr_all_cat_raw = pd.concat([tr_raw_cat, tr_row_cat], axis=1)
    all_cat_cols = list(tr_all_cat_raw.columns)

    encoders, embedding_info = build_enriched_categorical_encoders(
        tr_all_cat_raw.loc[tr_idx], all_cat_cols
    )
    total_emb_dims = sum(v["embedding_dim"] for v in embedding_info.values())
    print(f"    Categorical features: {len(all_cat_cols)} | Total Embedding Dim: {total_emb_dims}")

    tr_cat_encoded = transform_enriched_categoricals(tr_all_cat_raw, encoders, all_cat_cols)
    del tr_row_cat, tr_raw_cat, tr_all_cat_raw

    tr_base_num = prepare_base_continuous(df_train_full)
    tr_ent_num = transform_train_entity_profiles(df_train_full, entity_profiles)
    tr_v_num, v_no_q = transform_clean_v_pipeline(df_train_full, v_artifacts)

    # 5-fold stratified OOF target encoding strictly inside TrainSplit -> mapped to Val
    val_split_raw = df_train_full.loc[va_idx]
    tr_split_te, va_split_te, te_maps = fit_transform_oof_target_encoding(
        train_split_raw, val_split_raw, smoothing=25.0, n_splits=5, seed=RANDOM_SEED
    )
    tr_oof_te = pd.concat([tr_split_te, va_split_te]).reindex(df_train_full.index)
    del val_split_raw, tr_split_te, va_split_te

    # Align causal streaming features strictly by TransactionID preserving df_train_full order
    tr_causal_num = causal_feats.loc[df_train_full[ID_COL].to_numpy()].reset_index(drop=True)
    tr_causal_num.index = df_train_full.index

    tr_all_num = pd.concat([tr_base_num, tr_row_num, tr_ent_num, tr_oof_te, tr_v_num, tr_causal_num], axis=1)
    no_quantile_set = set(row_no_q + v_no_q + causal_no_q)
    bounded_cols = [c for c in tr_all_num.columns if c in no_quantile_set]
    quant_cols = [c for c in tr_all_num.columns if c not in no_quantile_set]

    print(f"    Numerical features: {tr_all_num.shape[1]} total ({len(quant_cols)} RankGauss continuous, {len(bounded_cols)} bounded/binary)")

    # Fit QuantileTransformer (RankGauss) + post-StandardScaler strictly on TrainSplit continuous features
    t_q = time.time()
    qt = QuantileTransformer(
        n_quantiles=2000,
        output_distribution="normal",
        subsample=250000,
        random_state=RANDOM_SEED
    )
    qt.fit(tr_all_num.loc[tr_idx, quant_cols])
    q_tr_all = qt.transform(tr_all_num[quant_cols]).astype(np.float32)
    # Neutral 0.0 fill AFTER RankGauss preserves non-missing CDF resolution and isolates missingness!
    q_tr_all = np.nan_to_num(q_tr_all, nan=0.0, posinf=5.2, neginf=-5.2)

    # Zero-mean unit-variance post-scaling fixes zero-inflated RankGauss offsets (e.g. C4/C8/C10)
    is_tr_mask = is_train_split.to_numpy()
    post_scaler = StandardScaler().fit(q_tr_all[is_tr_mask])
    q_tr_all = np.clip(post_scaler.transform(q_tr_all), -8.0, 8.0).astype(np.float32)

    b_tr_all = np.nan_to_num(tr_all_num[bounded_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)

    all_num_cols = quant_cols + bounded_cols
    num_df_final = pd.DataFrame(
        np.hstack([q_tr_all, b_tr_all]),
        columns=all_num_cols,
        index=df_train_full.index
    )
    print(f"    RankGauss + post-scaler completed in {time.time() - t_q:.2f}s | Train+Val max|z| = {np.abs(num_df_final.to_numpy()).max():.3f}")

    # Export Train & Val Parquets
    print("\n[4/6] Exporting train_enriched.parquet and val_enriched.parquet...")
    df_meta_cols = df_train_full[[ID_COL, TIME_COL, TARGET_COL]]
    df_enriched_full = pd.concat([df_meta_cols, tr_cat_encoded, num_df_final], axis=1)

    train_enriched = df_enriched_full.loc[tr_idx]
    val_enriched = df_enriched_full.loc[va_idx]

    train_enriched.to_parquet(DATA_PROCESSED_DIR / "train_enriched.parquet", index=False)
    val_enriched.to_parquet(DATA_PROCESSED_DIR / "val_enriched.parquet", index=False)
    print(f"    Saved train_enriched.parquet: {train_enriched.shape}")
    print(f"    Saved val_enriched.parquet:   {val_enriched.shape}")

    num_train_samples = int(len(train_enriched))
    num_val_samples = int(len(val_enriched))

    del df_train_full, train_split_raw, tr_row_num, tr_cat_encoded
    del tr_base_num, tr_ent_num, tr_oof_te, tr_v_num, tr_causal_num, tr_all_num, num_df_final
    del df_enriched_full, train_enriched, val_enriched
    gc.collect()

    # 4. Load & Transform Test Set
    print("\n[5/6] Loading and transforming test set (preserving exact Kaggle ID order)...")
    df_te_t = pd.read_csv(TEST_TRANS_PATH)
    df_te_i = pd.read_csv(TEST_IDENT_PATH)
    rename_dict = {col: col.replace("-", "_") for col in df_te_i.columns if "-" in col}
    if rename_dict:
        df_te_i = df_te_i.rename(columns=rename_dict)
    df_test = pd.merge(df_te_t, df_te_i, on=ID_COL, how="left")
    del df_te_t, df_te_i
    gc.collect()

    te_row_cat, te_row_num, _ = extract_row_level_features(
        df_test, raw_trans_cols, raw_ident_cols, V_COLS
    )
    te_all_cat_raw = pd.concat([df_test[ALL_CATEGORICAL_FEATURES], te_row_cat], axis=1)
    te_cat_encoded = transform_enriched_categoricals(te_all_cat_raw, encoders, all_cat_cols)
    del te_row_cat, te_all_cat_raw

    te_base_num = prepare_base_continuous(df_test)
    te_ent_num = transform_train_entity_profiles(df_test, entity_profiles)
    te_oof_te = transform_target_encoding(df_test, te_maps)
    te_v_num, _ = transform_clean_v_pipeline(df_test, v_artifacts)

    te_causal_num = causal_feats.loc[df_test[ID_COL].to_numpy()].reset_index(drop=True)
    te_causal_num.index = df_test.index
    del causal_feats
    gc.collect()

    te_all_num = pd.concat([te_base_num, te_row_num, te_ent_num, te_oof_te, te_v_num, te_causal_num], axis=1)

    q_te_all = qt.transform(te_all_num[quant_cols]).astype(np.float32)
    q_te_all = np.nan_to_num(q_te_all, nan=0.0, posinf=5.2, neginf=-5.2)
    q_te_all = np.clip(post_scaler.transform(q_te_all), -8.0, 8.0).astype(np.float32)
    b_te_all = np.nan_to_num(te_all_num[bounded_cols].to_numpy(dtype=np.float32), nan=0.0, posinf=1.0, neginf=-1.0)

    te_num_df = pd.DataFrame(
        np.hstack([q_te_all, b_te_all]),
        columns=all_num_cols,
        index=df_test.index
    )
    print(f"    Test max|z| = {np.abs(te_num_df.to_numpy()).max():.3f} | Any NaN = {te_num_df.isna().any().any()}")

    test_enriched = pd.concat([df_test[[ID_COL, TIME_COL]], te_cat_encoded, te_num_df], axis=1)
    test_enriched.to_parquet(DATA_PROCESSED_DIR / "test_enriched.parquet", index=False)
    print(f"    Saved test_enriched.parquet:  {test_enriched.shape}")

    # 5. Save Metadata & Preprocessing Artifacts
    print("\n[6/6] Saving metadata_enriched.json and enriched_artifacts.pkl...")
    meta_enriched = {
        "num_train_samples": num_train_samples,
        "num_val_samples": num_val_samples,
        "num_test_samples": int(len(test_enriched)),
        "target_column": TARGET_COL,
        "categorical_columns": all_cat_cols,
        "numerical_columns": all_num_cols,
        "quant_columns": quant_cols,
        "bounded_columns": bounded_cols,
        "embedding_info": embedding_info,
        "top_raw_v_features": v_artifacts["top_raw_v"],
        "pca_components_per_cluster": {k: int(v["k"]) for k, v in v_artifacts["cluster_models"].items()}
    }
    with open(DATA_PROCESSED_DIR / "metadata_enriched.json", "w") as f:
        json.dump(meta_enriched, f, indent=2)

    joblib.dump({
        "encoders": encoders,
        "entity_profiles": entity_profiles,
        "te_maps": te_maps,
        "v_artifacts": v_artifacts,
        "quantile_transformer": qt,
        "post_scaler": post_scaler,
        "quant_cols": quant_cols,
        "bounded_cols": bounded_cols,
        "all_cat_cols": all_cat_cols
    }, DATA_PROCESSED_DIR / "enriched_artifacts.pkl")

    print(f"\n[SUCCESS] Enriched preprocessing completed in {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    process_and_export_enriched()
