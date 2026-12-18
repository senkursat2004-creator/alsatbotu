"""GPU-accelerated Pre-LN Temporal Transformer for large-scale financial time-series forecasting."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from alsatbotu.config import TransformerParams
from alsatbotu.models.base import BaseTradingModel
from alsatbotu.models.lstm import _build_sequences


class _SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1024) -> None:
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"Transformer d_model must be even, got {d_model}")
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError(f"Sequence length {x.size(1)} exceeds positional encoding max_len {self.pe.size(1)}")
        return x + self.pe[:, : x.size(1), :]


class _TemporalTransformerNet(nn.Module):
    """Pre-LN Transformer Encoder with attention pooling + last-step residual head."""

    def __init__(
        self,
        input_size: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_enc = _SinusoidalPositionalEncoding(d_model=d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.attn_pool = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pos_enc(self.input_proj(x))
        h = self.encoder(h)
        attn_weights = torch.softmax(self.attn_pool(h), dim=1)
        pooled = torch.sum(h * attn_weights, dim=1)
        last_step = h[:, -1, :]
        fused = torch.cat([pooled, last_step], dim=-1)
        return self.head(fused)


class TemporalTransformerTradingModel(BaseTradingModel):
    """Scalable PyTorch Temporal Transformer supporting CUDA AMP (FP16) on Colab/Cloud GPUs."""

    model_type = "transformer"

    def __init__(
        self,
        params: TransformerParams | None = None,
        lookback_window: int = 60,
        random_state: int = 42,
    ) -> None:
        self.params = params or TransformerParams()
        self.lookback_window = lookback_window
        self.random_state = random_state
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.input_size: int | None = None
        self.net: _TemporalTransformerNet | None = None

    def parameter_count(self) -> int:
        if self.net is None:
            return 0
        return int(sum(p.numel() for p in self.net.parameters() if p.requires_grad))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        train_groups: np.ndarray | None = None,
        val_groups: np.ndarray | None = None,
    ) -> dict[str, Any]:
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        effective_lookback = min(self.lookback_window, max(5, len(X_val) - 1))
        self.lookback_window = effective_lookback
        self.input_size = X_train.shape[1]

        X_tr_seq, y_tr_seq = _build_sequences(X_train, y_train, self.lookback_window, group_ids=train_groups)
        X_va_seq, y_va_seq = _build_sequences(X_val, y_val, self.lookback_window, group_ids=val_groups)
        assert y_tr_seq is not None and y_va_seq is not None

        train_ds = TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_seq.astype(np.int64)))
        val_ds = TensorDataset(torch.from_numpy(X_va_seq), torch.from_numpy(y_va_seq.astype(np.int64)))

        train_loader = DataLoader(train_ds, batch_size=self.params.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=self.params.batch_size, shuffle=False)

        counts = np.bincount(y_tr_seq, minlength=3).astype(np.float32)
        weights = np.where(counts > 0, len(y_tr_seq) / (3.0 * np.maximum(counts, 1.0)), 1.0)
        class_weights = torch.tensor(weights, dtype=torch.float32, device=self.device)

        self.net = _TemporalTransformerNet(
            input_size=self.input_size,
            d_model=self.params.d_model,
            nhead=self.params.nhead,
            num_layers=self.params.num_layers,
            dim_feedforward=self.params.dim_feedforward,
            dropout=self.params.dropout,
        ).to(self.device)

        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.params.learning_rate, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.params.epochs))

        use_amp = bool(self.params.use_amp and self.device.type == "cuda")
        grad_scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        train_losses: list[float] = []
        val_losses: list[float] = []
        patience = 8
        no_improve = 0

        for _epoch in range(self.params.epochs):
            self.net.train()
            tr_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                if use_amp and grad_scaler is not None:
                    with torch.amp.autocast("cuda"):
                        logits = self.net(xb)
                        loss = criterion(logits, yb)
                    grad_scaler.scale(loss).backward()
                    grad_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                else:
                    logits = self.net(xb)
                    loss = criterion(logits, yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.net.parameters(), max_norm=1.0)
                    optimizer.step()
                tr_loss += float(loss.item()) * len(xb)
            scheduler.step()
            tr_loss /= max(len(train_ds), 1)

            self.net.eval()
            va_loss = 0.0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(self.device), yb.to(self.device)
                    logits = self.net(xb)
                    va_loss += float(criterion(logits, yb).item()) * len(xb)
            va_loss /= max(len(val_ds), 1)

            train_losses.append(tr_loss)
            val_losses.append(va_loss)

            if va_loss < best_val_loss:
                best_val_loss = va_loss
                best_state = {k: v.detach().cpu().clone() for k, v in self.net.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        if best_state is not None:
            self.net.load_state_dict(best_state)

        return {
            "device": str(self.device),
            "amp_enabled": use_amp,
            "parameters": self.parameter_count(),
            "lookback_window": self.lookback_window,
            "best_val_loss": best_val_loss,
            "train_losses": train_losses,
            "val_losses": val_losses,
        }

    def predict_proba(self, X: np.ndarray, group_ids: np.ndarray | None = None) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("TemporalTransformer model has not been fitted yet.")
        n = len(X)
        probs = np.zeros((n, 3), dtype=np.float64)
        probs[:, 1] = 1.0
        if group_ids is not None:
            for gid in pd.unique(group_ids):
                idx = np.flatnonzero(group_ids == gid)
                if len(idx) >= self.lookback_window:
                    probs[idx] = self.predict_proba(X[idx], group_ids=None)
            return probs
        if n < self.lookback_window:
            return probs

        seqs, _ = _build_sequences(X, None, self.lookback_window)
        self.net.eval()
        preds: list[np.ndarray] = []
        batch_size = max(64, self.params.batch_size)
        with torch.no_grad():
            for start in range(0, len(seqs), batch_size):
                batch = torch.from_numpy(seqs[start : start + batch_size]).to(self.device)
                logits = self.net(batch)
                p = torch.softmax(logits, dim=-1).cpu().numpy()
                preds.append(p)
        probs[self.lookback_window - 1 :] = np.vstack(preds)
        return probs

    def save(self, path: Path) -> None:
        if self.net is None or self.input_size is None:
            raise RuntimeError("Cannot save unfitted TemporalTransformer model.")
        path.parent.mkdir(parents=True, exist_ok=True)
        # Save pure tensor state_dict + separate JSON metadata for safe weights_only=True loading
        torch.save(self.net.state_dict(), path)
        meta = {
            "params": self.params.model_dump(),
            "lookback_window": self.lookback_window,
            "random_state": self.random_state,
            "input_size": self.input_size,
        }
        path.with_suffix(".pt.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> TemporalTransformerTradingModel:
        meta_path = path.with_suffix(".pt.meta.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            state_dict = torch.load(path, map_location="cpu", weights_only=True)
            inst = cls(
                params=TransformerParams(**meta["params"]),
                lookback_window=int(meta["lookback_window"]),
                random_state=int(meta["random_state"]),
            )
            inst.input_size = int(meta["input_size"])
        else:
            # Legacy fallback for older bundles without sidecar JSON metadata
            payload = torch.load(path, map_location="cpu", weights_only=False)
            inst = cls(
                params=TransformerParams(**payload["params"]),
                lookback_window=payload["lookback_window"],
                random_state=payload["random_state"],
            )
            inst.input_size = int(payload["input_size"])
            state_dict = payload["state_dict"]

        inst.net = _TemporalTransformerNet(
            input_size=inst.input_size,
            d_model=inst.params.d_model,
            nhead=inst.params.nhead,
            num_layers=inst.params.num_layers,
            dim_feedforward=inst.params.dim_feedforward,
            dropout=inst.params.dropout,
        ).to(inst.device)
        inst.net.load_state_dict(state_dict)
        inst.net.eval()
        return inst
