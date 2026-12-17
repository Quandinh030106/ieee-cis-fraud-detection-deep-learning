import torch
import torch.nn as nn
from typing import Dict, List, Optional


class TabularEntityEmbeddingNN(nn.Module):
    """
    Deep Tabular Architecture with learned Entity Embeddings for categorical attributes
    and Batch-Normalized continuous feature streams.
    
    Mathematical Formulation:
        z_cat = Concat([E_i(x_i) for i in 1..49])
        z_num = BatchNorm(x_num)
        h_0   = Concat([z_cat, z_num])
        h_l   = Dropout(ReLU(BatchNorm(Linear(h_{l-1})))) + SkipConnection
        y_hat = Linear(h_L)  (Raw logit output)
    """
    def __init__(
        self,
        embedding_info: Dict[str, Dict[str, int]],
        cat_cols: List[str],
        num_features: int,
        hidden_dims: List[int] = [256, 128, 64],
        dropout_rate: float = 0.25,
        use_residual: bool = True
    ):
        super().__init__()
        self.cat_cols = cat_cols
        self.use_residual = use_residual

        # 1. Dedicated Entity Embedding layers
        self.embeddings = nn.ModuleList()
        total_emb_dim = 0
        for col in cat_cols:
            info = embedding_info[col]
            num_classes = info['num_classes']
            emb_dim = info['embedding_dim']
            emb_layer = nn.Embedding(num_classes, emb_dim)
            # Xavier normal initialization for embedding weights
            nn.init.xavier_normal_(emb_layer.weight)
            self.embeddings.append(emb_layer)
            total_emb_dim += emb_dim

        # 2. Continuous feature normalization
        self.num_bn = nn.BatchNorm1d(num_features) if num_features > 0 else nn.Identity()

        # 3. Backbone MLP with Residual skip-connections
        total_input_dim = total_emb_dim + num_features
        layers = nn.ModuleList()
        prev_dim = total_input_dim

        for hidden_dim in hidden_dims:
            block = nn.Sequential(
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout_rate)
            )
            layers.append(block)
            prev_dim = hidden_dim

        self.mlp_layers = layers

        # Optional linear projection for residual skip connection if dimensions mismatch
        if use_residual:
            self.skip_projections = nn.ModuleList()
            prev_dim = total_input_dim
            for hidden_dim in hidden_dims:
                if prev_dim != hidden_dim:
                    self.skip_projections.append(nn.Linear(prev_dim, hidden_dim, bias=False))
                else:
                    self.skip_projections.append(nn.Identity())
                prev_dim = hidden_dim

        # 4. Final classification head (unscaled logit output)
        self.head = nn.Linear(hidden_dims[-1], 1)

    def forward(self, cat_x: torch.Tensor, num_x: torch.Tensor) -> torch.Tensor:
        # cat_x: (B, num_cats), num_x: (B, num_features)
        emb_outputs = []
        for i, emb_layer in enumerate(self.embeddings):
            # Extract categorical column index
            col_tokens = cat_x[:, i]
            emb_outputs.append(emb_layer(col_tokens))

        z_cat = torch.cat(emb_outputs, dim=-1)
        z_num = self.num_bn(num_x)

        h = torch.cat([z_cat, z_num], dim=-1)

        # Forward through MLP layers with optional residual connections
        for idx, layer in enumerate(self.mlp_layers):
            if self.use_residual:
                skip = self.skip_projections[idx](h)
                h = layer(h) + skip
            else:
                h = layer(h)

        logits = self.head(h)
        return logits


class BaselineLinearClassifier(nn.Module):
    """
    Linear logistic regression baseline (for ablation and sanity check).
    """
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class LowRankCrossBlock(nn.Module):
    """
    DCN-v2 low-rank explicit feature crossing layer:
        x_{l+1} = x_0 * (V_l (U_l^T x_l) + b_l) + x_l
    Captures bounded multiplicative feature interactions alongside deep representations.
    """
    def __init__(self, dim: int, rank: int = 64, dropout: float = 0.1):
        super().__init__()
        self.u_proj = nn.Linear(dim, rank, bias=False)
        self.v_proj = nn.Linear(rank, dim, bias=True)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x0: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        cross_term = self.v_proj(self.u_proj(x))
        return self.norm(x + self.drop(x0 * cross_term))


class ResidualPreNormBlock(nn.Module):
    """Pre-norm residual MLP block with SiLU activation and internal dropout."""
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class RegularizedDCNTabularNN(nn.Module):
    """
    Regularized Parallel Deep & Cross Tabular Neural Network (DCN-v2 + ResNet-Tabular):
    - Applies Embedding Dropout to prevent rare high-cardinality entity memorization
    - Normalizes continuous inputs via BatchNorm + LayerNorm stem
    - Parallel Low-Rank Cross Network (explicit feature interactions) + Pre-Norm Residual MLP
    """
    def __init__(
        self,
        embedding_info: Dict[str, Dict[str, int]],
        cat_cols: List[str],
        num_features: int,
        cross_layers: int = 2,
        cross_rank: int = 64,
        hidden_dim: int = 256,
        num_res_blocks: int = 3,
        emb_dropout: float = 0.20,
        col_dropout: float = 0.0,
        dropout_rate: float = 0.25
    ):
        super().__init__()
        self.cat_cols = cat_cols
        self.col_dropout = col_dropout
        self.embeddings = nn.ModuleList()
        total_emb_dim = 0
        for col in cat_cols:
            info = embedding_info[col]
            emb_layer = nn.Embedding(info['num_classes'], info['embedding_dim'])
            nn.init.normal_(emb_layer.weight, mean=0.0, std=0.05)
            self.embeddings.append(emb_layer)
            total_emb_dim += info['embedding_dim']

        self.emb_drop = nn.Dropout(p=emb_dropout)
        self.num_bn = nn.BatchNorm1d(num_features) if num_features > 0 else nn.Identity()

        total_input_dim = total_emb_dim + num_features
        self.input_norm = nn.LayerNorm(total_input_dim)
        self.input_drop = nn.Dropout(p=0.10)

        # Parallel Cross Branch
        self.cross_blocks = nn.ModuleList([
            LowRankCrossBlock(total_input_dim, rank=cross_rank, dropout=0.10)
            for _ in range(cross_layers)
        ])

        # Parallel Deep Residual Branch
        self.deep_stem = nn.Sequential(
            nn.Linear(total_input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(p=dropout_rate)
        )
        self.res_blocks = nn.ModuleList([
            ResidualPreNormBlock(hidden_dim, dropout=dropout_rate)
            for _ in range(num_res_blocks)
        ])
        self.deep_norm = nn.LayerNorm(hidden_dim)

        self.head = nn.Linear(total_input_dim + hidden_dim, 1)

    def forward(self, cat_x: torch.Tensor, num_x: torch.Tensor) -> torch.Tensor:
        emb_outputs = [emb(cat_x[:, i]) for i, emb in enumerate(self.embeddings)]
        if self.col_dropout > 0.0 and self.training:
            keep_prob = 1.0 - self.col_dropout
            emb_outputs = [
                e * (torch.bernoulli(torch.full((e.size(0), 1), keep_prob, device=e.device)) / keep_prob)
                for e in emb_outputs
            ]
        z_cat = self.emb_drop(torch.cat(emb_outputs, dim=-1))
        z_num = self.num_bn(num_x)

        x0 = self.input_drop(self.input_norm(torch.cat([z_cat, z_num], dim=-1)))

        x_cross = x0
        for c_block in self.cross_blocks:
            x_cross = c_block(x0, x_cross)

        h_deep = self.deep_stem(x0)
        for r_block in self.res_blocks:
            h_deep = r_block(h_deep)
        h_deep = self.deep_norm(h_deep)

        combined = torch.cat([x_cross, h_deep], dim=-1)
        return self.head(combined)
