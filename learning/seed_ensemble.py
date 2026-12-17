"""

Idea: train the same model with 5 different seeds, then AVERAGE their fraud
probabilities. Different seeds make slightly different mistakes; averaging
cancels some of them out.

Fair comparison (same model, same data, only "1 model vs average of N"):
  - each single seed
  - average of 3 seeds (52-54) and average of all 5 (52-56)
  - Quân's 4-model blend from the README (0.9062 / 0.5473) for reference

Saves predictions to learning/results/preds/ so nothing needs retraining.
Run:  python learning/seed_ensemble.py
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "learning"))
from src.dataset import FastTensorBatchLoader  # noqa: E402
from src.run_regularized_tuning import build_decoupled_optimizer  # noqa: E402
from src.train import evaluate_epoch, train_model  # noqa: E402
from experiments_dcn import DEVICE, PROC, make_model, scores  # noqa: E402

PREDS = ROOT / "learning" / "results" / "preds"
PREDS.mkdir(parents=True, exist_ok=True)
SEEDS = [52, 53, 54, 55, 56]

meta = json.load(open(PROC / "metadata_enriched.json"))
cats = [c for c in meta["categorical_columns"] if c not in ("card1_addr1_cat", "card1_Pemail_cat")]
nums, target = meta["numerical_columns"], meta["target_column"]
val = pd.read_parquet(PROC / "val_enriched.parquet")
val_loader = FastTensorBatchLoader(val, cats, nums, target, batch_size=4096, shuffle=False)
criterion = nn.BCEWithLogitsLoss()

todo = [s for s in SEEDS if not (PREDS / f"seed_{s}.npy").exists()]
if todo:
    train = pd.read_parquet(PROC / "train_enriched.parquet")
    train_loader = FastTensorBatchLoader(train, cats, nums, target, batch_size=2048, shuffle=True)
    del train
for seed in todo:
    print(f"\n=== training seed {seed}", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model(meta, cats)
    opt = build_decoupled_optimizer(model, lr=6e-4, emb_wd=2e-2, backbone_wd=5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8, eta_min=1e-5)
    train_model(model, train_loader, val_loader, criterion, opt, scheduler=sch,
                max_epochs=8, patience=3, device=DEVICE)
    _, _, y, p = evaluate_epoch(model, val_loader, criterion, DEVICE)
    np.save(PREDS / f"seed_{seed}.npy", p)
    np.save(PREDS / "y_val.npy", y)

y = np.load(PREDS / "y_val.npy")
P = {s: np.load(PREDS / f"seed_{s}.npy") for s in SEEDS}

rows = [{"what": f"single seed {s}", **scores(y, P[s])} for s in SEEDS]
single = pd.DataFrame(rows)

# every possible group of 3 seeds out of 5 -> how good is "average of 3" usually?
trios = [scores(y, np.mean([P[s] for s in c], axis=0)) for c in itertools.combinations(SEEDS, 3)]
trios = pd.DataFrame(trios)

all5 = scores(y, np.mean([P[s] for s in SEEDS], axis=0))

print("\nSINGLE MODELS\n" + single.round(4).to_string(index=False))
print("\nSUMMARY")
summary = pd.DataFrame([
    {"what": "single model (mean of 5)", **single[["roc_auc", "pr_auc", "f1"]].mean().to_dict()},
    {"what": "average of 3 seeds (mean of 10 trios)", **trios[["roc_auc", "pr_auc", "f1"]].mean().to_dict()},
    {"what": "average of 3 seeds (worst trio)", "roc_auc": trios.roc_auc.min(), "pr_auc": trios.pr_auc.min(), "f1": trios.f1.min()},
    {"what": "average of all 5 seeds", **{k: all5[k] for k in ("roc_auc", "pr_auc", "f1")}},
    {"what": "Quan's 4-model blend (README)", "roc_auc": 0.9062, "pr_auc": 0.5473, "f1": 0.5456},
])
print(summary.round(4).to_string(index=False))
summary.to_csv(ROOT / "learning" / "results" / "seed_ensemble.csv", index=False)
