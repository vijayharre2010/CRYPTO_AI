import torch
import torch.nn as nn
import yaml
import os
import pandas as pd
import numpy as np
from typing import Tuple, Optional

FEATURE_SIZE = 19  # Number of input features from preprocess.py

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 500):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        pe[:, 0, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, d_model]
        """
        seq_len = x.size(1)
        # Ensure we have enough positional encoding
        if seq_len > self.pe.size(0):
            position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1).float()
            div_term = torch.exp(torch.arange(0, self.pe.size(2), 2).float() * (-np.log(10000.0) / self.pe.size(2)))
            pe = torch.zeros(seq_len, 1, self.pe.size(2))
            pe[:, 0, 0::2] = torch.sin(position * div_term)
            pe[:, 0, 1::2] = torch.cos(position * div_term)
            pe = pe.to(x.device)
            x = x + pe
        else:
            x = x + self.pe[:seq_len].transpose(0, 1)  # (seq_len, 1, d_model) -> (1, seq_len, d_model)
        return self.dropout(x)

class TradingTransformer(nn.Module):
    """
    Transformer encoder for sequence-to-scalar prediction of next return.
    Input: (batch, seq_len, feature_size=19)
    Output: (batch, prediction_length) typically 1 for next return.
    """
    def __init__(
        self,
        feature_size: int = FEATURE_SIZE,
        seq_len: int = 168,
        pred_len: int = 1,
        d_model: int = 512,
        nhead: int = 8,
        num_layers: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.feature_size = feature_size
        self.seq_len = seq_len
        self.pred_len = pred_len

        self.input_projection = nn.Linear(feature_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="relu",
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, pred_len),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, feature_size)
        Returns:
            predictions: (batch_size, pred_len)
        """
        # Project input
        x = self.input_projection(x)  # (batch, seq, d_model)

        # Add positional encoding
        x = self.pos_encoder(x)

        # Transformer encoder
        x = self.transformer_encoder(x)  # (batch, seq, d_model)

        # Global average pooling over sequence
        x = x.mean(dim=1)  # (batch, d_model)

        # Prediction head
        pred = self.output_head(x)  # (batch, pred_len)
        return pred

def create_model(config_path: str = "config.yaml") -> TradingTransformer:
    with open(config_path, "r") as f:
        model_cfg = yaml.safe_load(f)["model"]

    model = TradingTransformer(
        seq_len=model_cfg["context_length"],
        pred_len=model_cfg["prediction_length"],
        d_model=model_cfg["d_model"],
        nhead=model_cfg["num_attention_heads"],
        num_layers=model_cfg["num_hidden_layers"],
        dropout=model_cfg["dropout"],
    )
    return model

def load_best_model(checkpoint_dir: str = "checkpoints/", config_path: str = "config.yaml") -> Tuple[TradingTransformer, float]:
    """
    Load the previous best model checkpoint (highest Sharpe).
    """
    model = create_model(config_path)
    best_sharpe = 0.0

    if os.path.exists(checkpoint_dir):
        checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith(".pth")]
        if checkpoints:
            # Find best by Sharpe in filename
            def get_sharpe(fn):
                if "sharpe_" in fn:
                    try:
                        return float(fn.split("sharpe_")[1].split(".")[0])
                    except ValueError:
                        pass
                return -np.inf
            best_ckpt = max(checkpoints, key=get_sharpe)
            ckpt_path = os.path.join(checkpoint_dir, best_ckpt)
            ckpt = torch.load(ckpt_path, map_location="cpu")
            model.load_state_dict(ckpt["model_state_dict"])
            best_sharpe = ckpt.get("sharpe_ratio", 0.0)
            print(f"Loaded best model from {best_ckpt} (Sharpe: {best_sharpe:.3f})")

    return model, best_sharpe

def save_model(model: TradingTransformer, optimizer: torch.optim.Optimizer, epoch: int, sharpe_ratio: float, checkpoint_dir: str = "checkpoints/"):
    os.makedirs(checkpoint_dir, exist_ok=True)
    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    filename = f"trading_transformer_{timestamp}_sharpe_{sharpe_ratio:.3f}.pth"
    path = os.path.join(checkpoint_dir, filename)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "sharpe_ratio": sharpe_ratio,
        },
        path
    )
    print(f"Saved model checkpoint: {path}")