"""
Seed test for Quân's best single model: "Anti-Mem DCN-ResNet, BCE" (Exp 9 in
src/run_regularized_tuning.py, README: ROC-AUC 0.9044, PR-AUC 0.5344).
Same settings, only the seed changes. Saves only to learning/results/.

Run:  python learning/experiments_dcn.py check   (score Quân's saved model on the rebuilt data)
      python learning/experiments_dcn.py train   (train with 3 seeds; finished seeds are skipped)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
from src.dataset import FastTensorBatchLoader  # noqa: E402
from src.evaluate import evaluate_predictions  # noqa: E402
from src.models import RegularizedDCNTabularNN  # noqa: E402
from src.run_regularized_tuning import build_decoupled_optimizer  # noqa: E402
from src.train import evaluate_epoch, train_model  # noqa: E402

PROC = ROOT / "data" / "processed"
OUT = ROOT / "learning" / "results"
OUT.mkdir(parents=True, exist_ok=True)
RESULTS, HISTORY = OUT / "experiments_dcn.csv", OUT / "history_dcn.csv"
SEEDS = [52, 53, 54]  # 52 = the seed Quân used (RANDOM_SEED 42 + 10)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_model(meta, cats):
    return RegularizedDCNTabularNN(meta["embedding_info"], cats, len(meta["numerical_columns"]),
                                   cross_layers=2, cross_rank=64, hidden_dim=256, num_res_blocks=3,
                                   emb_dropout=0.30, col_dropout=0.25, dropout_rate=0.35).to(DEVICE)


def scores(y, p):
    m = evaluate_predictions(y, p)
    return {"roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
            "f1": m["optimal_metrics"]["f1_score"], "cutoff": m["optimal_threshold"]}


def append_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, mode="a", header=not path.exists(), index=False)


if __name__ == "__main__":
    mode = (sys.argv[1:] or ["check"])[0]
    meta = json.load(open(PROC / "metadata_enriched.json"))
    cats = [c for c in meta["categorical_columns"] if c not in ("card1_addr1_cat", "card1_Pemail_cat")]
    nums, target = meta["numerical_columns"], meta["target_column"]
    val = pd.read_parquet(PROC / "val_enriched.parquet")
    val_loader = FastTensorBatchLoader(val, cats, nums, target, batch_size=4096, shuffle=False)
    criterion = nn.BCEWithLogitsLoss()

    if mode == "check":
        model = make_model(meta, cats)
        model.load_state_dict(torch.load(ROOT / "saved_models" / "dcn_reg_bce_enriched.pt",
                                         map_location=DEVICE, weights_only=True))
        _, _, y, p = evaluate_epoch(model, val_loader, criterion, DEVICE)
        s = scores(y, p)
        print(f"Quân's saved model on the rebuilt data: ROC-AUC {s['roc_auc']:.4f} | PR-AUC {s['pr_auc']:.4f}"
              f" | F1 {s['f1']:.4f}   (README: 0.9044 / 0.5344 / 0.5333)")
        sys.exit()

    train = pd.read_parquet(PROC / "train_enriched.parquet")
    train_loader = FastTensorBatchLoader(train, cats, nums, target, batch_size=2048, shuffle=True)
    del train
    for seed in SEEDS:
        if RESULTS.exists() and (pd.read_csv(RESULTS).seed == seed).any():
            print(f"skip seed {seed}: already done")
            continue
        print(f"\n=== Anti-Mem DCN, BCE | seed {seed}")
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = make_model(meta, cats)
        optimizer = build_decoupled_optimizer(model, lr=6e-4, emb_wd=2e-2, backbone_wd=5e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8, eta_min=1e-5)
        out = train_model(model, train_loader, val_loader, criterion, optimizer, scheduler=scheduler,
                          max_epochs=8, patience=3, device=DEVICE)
        _, _, y, p = evaluate_epoch(model, val_loader, criterion, DEVICE)
        h = out["history"]
        append_csv(HISTORY, [{"seed": seed, "epoch": i + 1, "train_auc": h["train_auc"][i],
                              "val_auc": h["val_auc"][i]} for i in range(len(h["val_auc"]))])
        append_csv(RESULTS, [{"seed": seed, **scores(y, p), "best_epoch": int(np.argmax(h["val_auc"])) + 1,
                              "epochs_run": len(h["val_auc"]), "minutes": sum(h["epoch_times"]) / 60}])

    res = pd.read_csv(RESULTS)
    print("\nEVERY RUN\n" + res.round(4).to_string(index=False))
    print("\nAVERAGE / SPREAD (std)\n" + res[["roc_auc", "pr_auc", "f1"]].agg(["mean", "std", "min", "max"]).round(4).to_string())
