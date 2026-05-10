"""
DengueTransfer-LK — Tier C: Transfer Learning LSTM
====================================================
Architecture:
  Phase 1 — PRETRAIN:  One shared LSTM trained on all 8 source districts combined.
                        The model learns seasonal dynamics, rainfall lag, epidemic
                        signatures — all the transferable patterns.

  Phase 2 — FINE-TUNE: For each target district individually, take the pretrained
                        weights and fine-tune on that district's limited data.
                        Only the output layer is re-initialised; the LSTM layers
                        retain source knowledge.

  Phase 3 — EVALUATE:  RMSE at 1/4/8/12 week lead times + outbreak detection F1.
                        Compare against baseline results from baseline_models.py.

Model details:
  - 2-layer stacked LSTM, hidden_size=64, dropout=0.2
  - Sequence length = 12 weeks look-back
  - Adam optimiser, lr=1e-3 (pretrain), lr=5e-4 (fine-tune)
  - Early stopping on validation loss (patience=15)
  - Multi-step: separate forward pass per lead time target

Usage:
    # Full run (recommended — ~10-15 min on CPU)
    python transfer_lstm.py

    # Quick test (fewer epochs, faster)
    python transfer_lstm.py --fast

    # Skip pretraining (load saved weights)
    python transfer_lstm.py --load-pretrained

Requirements:
    pip install torch    (CPU version is fine, GPU optional)
    pip install matplotlib pandas numpy scikit-learn
"""

import os
import sys
import argparse
import logging
import warnings
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mtick
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
import copy

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_FINAL = os.path.join(BASE_DIR, "data", "final")
OUT_DIR    = os.path.join(BASE_DIR, "outputs", "transfer_lstm")
FIG_DIR    = os.path.join(BASE_DIR, "outputs", "figures")
LOGS_DIR   = os.path.join(BASE_DIR, "logs")
os.makedirs(OUT_DIR,  exist_ok=True)
os.makedirs(FIG_DIR,  exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(LOGS_DIR, "transfer_lstm.log"), encoding="utf-8"),
    ]
)
log = logging.getLogger(__name__)

# ── PyTorch import with clear error message ────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"PyTorch {torch.__version__} | Device: {DEVICE}")
except ImportError:
    log.error("PyTorch not found. Install with: pip install torch")
    log.error("CPU-only: pip install torch --index-url https://download.pytorch.org/whl/cpu")
    sys.exit(1)

# ── Colours ───────────────────────────────────────────────────────────────────
TIER_COLORS = {"source": "#E63946", "target": "#2A9D8F", "validation": "#F4A261"}

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════
class Config:
    # Data
    TRAIN_CUTOFF  = 2022
    FINETUNE_YEARS = 2       # use last N years of target data for fine-tuning
    LEAD_TIMES    = [1, 4, 8, 12]
    OUTBREAK_PCT  = 75
    SEQ_LEN       = 12       # weeks of look-back window

    # Features
    FEATURES = [
        # Autoregressive — strongest predictors
        "cases_lag1w", "cases_lag2w", "cases_lag3w", "cases_lag4w",
        "cases_lag6w", "cases_lag8w", "cases_lag12w",
        # Rolling stats
        "cases_roll_mean_4w", "cases_roll_mean_8w", "cases_roll_std_4w",
        # Climate current
        "rainfall_mm", "temp_mean_c", "humidity_pct", "wind_speed_ms",
        # Climate lagged (4-8 weeks = Aedes aegypti cycle)
        "rainfall_mm_lag4w", "rainfall_mm_lag8w",
        "temp_mean_c_lag4w",
        # Seasonal encoding
        "week_sin", "week_cos", "month_sin", "month_cos",
        "sw_monsoon", "ne_monsoon",
        # District structural
        "pop_density",
    ]

    # Model architecture
    HIDDEN_SIZE   = 64
    NUM_LAYERS    = 2
    DROPOUT       = 0.2
    BIDIRECTIONAL = False

    # Pretraining
    PRETRAIN_EPOCHS  = 80
    PRETRAIN_LR      = 1e-3
    PRETRAIN_BATCH   = 64
    PRETRAIN_PATIENCE= 15

    # Fine-tuning
    FINETUNE_EPOCHS   = 60
    FINETUNE_LR       = 5e-4
    FINETUNE_BATCH    = 32
    FINETUNE_PATIENCE = 12
    FREEZE_LAYERS     = False  # if True, freeze LSTM layers, only train output

    # Fast mode overrides
    FAST_PRETRAIN_EPOCHS = 25
    FAST_FINETUNE_EPOCHS = 20

CFG = Config()


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING & PREPROCESSING
# ══════════════════════════════════════════════════════════════════════════════
def load_and_prepare(fast=False):
    log.info("Loading dataset...")
    df = pd.read_csv(
        os.path.join(DATA_FINAL, "dengue_climate_panel.csv"),
        parse_dates=["week_start"]
    )
    df["year"] = df["week_start"].dt.year
    df = df.sort_values(["district", "week_start"]).reset_index(drop=True)

    # Keep only available features
    feat_cols = [c for c in CFG.FEATURES if c in df.columns]
    log.info(f"Features: {len(feat_cols)}/{len(CFG.FEATURES)} available")
    CFG.FEATURES = feat_cols
    CFG.INPUT_SIZE = len(feat_cols)

    # Per-district outbreak threshold (from training data)
    thresholds = {}
    for dist in df["district"].unique():
        train_cases = df[
            (df["district"] == dist) & (df["year"] <= CFG.TRAIN_CUTOFF)
        ]["cases"]
        thresholds[dist] = np.percentile(train_cases, CFG.OUTBREAK_PCT)
    df["outbreak_threshold"] = df["district"].map(thresholds)

    # Per-district normalisation fitted on SOURCE training data only
    # This is correct: we normalise target districts using source statistics
    # (simulates the real transfer scenario where target stats are unknown)
    source_train = df[(df["tier"] == "source") & (df["year"] <= CFG.TRAIN_CUTOFF)]
    scalers = {}
    for feat in feat_cols:
     if feat == "cases":          # skip — handled per-district
        continue
    # Also skip AR lag cols and rolling cols derived from cases
     if any(x in feat for x in ["cases_lag", "cases_roll"]):
        continue
    mu  = source_train[feat].mean()
    std = source_train[feat].std() + 1e-8
    scalers[feat] = (mu, std)
    df[feat] = (df[feat] - mu) / std

    # Also normalise target variable (cases) per-district
    case_scalers = {}
    for dist in df["district"].unique():
        dist_train = df[(df["district"] == dist) & (df["year"] <= CFG.TRAIN_CUTOFF)]
        mu  = dist_train["cases"].mean()
        std = dist_train["cases"].std() + 1e-8
        case_scalers[dist] = (mu, std)

    log.info(f"Loaded: {df.shape} | {df['district'].nunique()} districts")
    log.info(f"Tiers: {df.groupby('tier')['district'].nunique().to_dict()}")
    return df, scalers, case_scalers, thresholds


def build_sequences(district_df, feat_cols, case_scalers, lead=1, split="train"):
    """
    Build (X, y) sequences for one district.
    X shape: (n_samples, SEQ_LEN, n_features)
    y shape: (n_samples,)  — normalised case count `lead` weeks ahead
    """
    dist = district_df["district"].iloc[0]
    mu, std = case_scalers[dist]

    if split == "train":
        data = district_df[district_df["year"] <= CFG.TRAIN_CUTOFF].copy()
    elif split == "finetune":
        # Fine-tune on last FINETUNE_YEARS of target training data
        max_yr   = CFG.TRAIN_CUTOFF
        min_yr   = max_yr - CFG.FINETUNE_YEARS + 1
        data     = district_df[
            (district_df["year"] >= min_yr) &
            (district_df["year"] <= max_yr)
        ].copy()
    else:  # test
        data = district_df[district_df["year"] > CFG.TRAIN_CUTOFF].copy()

    data = data.dropna(subset=feat_cols).reset_index(drop=True)

    X_list, y_list = [], []
    for i in range(CFG.SEQ_LEN, len(data) - lead + 1):
        seq = data[feat_cols].values[i - CFG.SEQ_LEN: i]  # (SEQ_LEN, n_feat)
        target_cases = data["cases"].values[i + lead - 1]  # raw cases
        target_norm  = (target_cases - mu) / std           # normalised target
        X_list.append(seq)
        y_list.append(target_norm)

    if not X_list:
        return None, None

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    return X, y


def sequences_to_tensors(X, y):
    """Convert float32 numpy arrays to torch tensors placed on the active device."""
    return (
        torch.tensor(X, dtype=torch.float32).to(DEVICE),
        torch.tensor(y, dtype=torch.float32).to(DEVICE),
    )


# ══════════════════════════════════════════════════════════════════════════════
# MODEL ARCHITECTURE
# ══════════════════════════════════════════════════════════════════════════════
class DengueLSTM(nn.Module):
    """
    2-layer stacked LSTM for dengue forecasting.

    Architecture:
        Input  → [LSTM Layer 1] → [LSTM Layer 2] → [Dropout] → [FC] → prediction

    The FC (fully connected) output layer is what gets re-initialised during
    fine-tuning. The LSTM layers retain pretrained weights.
    """
    def __init__(self, input_size, hidden_size=64, num_layers=2,
                 dropout=0.2, bidirectional=False):
        super().__init__()
        self.hidden_size   = hidden_size
        self.num_layers    = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * self.num_directions, 1)

        # Weight initialisation
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                param.data.fill_(0)
                # Forget gate bias = 1 (helps with long-term memory)
                n = param.size(0)
                param.data[n//4: n//2].fill_(1)

    def forward(self, x):
        """Forward pass: run LSTM over the sequence and apply FC to the last hidden state."""
        # x: (batch, seq_len, input_size)
        lstm_out, _ = self.lstm(x)
        # Take last timestep output
        last = lstm_out[:, -1, :]  # (batch, hidden * directions)
        out  = self.dropout(last)
        out  = self.fc(out)        # (batch, 1)
        return out.squeeze(-1)     # (batch,)

    def reset_output_layer(self):
        """Re-initialise the FC layer for fine-tuning on a new district."""
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def freeze_lstm(self):
        """Freeze LSTM parameters — only train FC layer during fine-tuning."""
        for param in self.lstm.parameters():
            param.requires_grad = False

    def unfreeze_all(self):
        """Re-enable gradient computation on all model parameters."""
        for param in self.parameters():
            param.requires_grad = True


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING UTILITIES
# ══════════════════════════════════════════════════════════════════════════════
class EarlyStopping:
    def __init__(self, patience=15, min_delta=1e-4):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best_loss  = np.inf
        self.counter    = 0
        self.best_state = None

    def __call__(self, val_loss, model):
        """Check for improvement; save best state. Returns True if patience is exhausted."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss  = val_loss
            self.counter    = 0
            self.best_state = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
        return self.counter >= self.patience

    def restore(self, model):
        """Load the best-validation-loss state dict back into the model."""
        if self.best_state:
            model.load_state_dict(self.best_state)


def train_one_epoch(model, loader, optimizer, criterion):
    """Run one training epoch; return mean loss over all samples."""
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        pred = model(X_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * len(X_batch)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, criterion):
    """Compute mean validation loss over all batches without updating weights."""
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in loader:
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            total_loss += loss.item() * len(X_batch)
    return total_loss / len(loader.dataset)


def train_model(model, X_train, y_train, X_val, y_val,
                epochs, lr, batch_size, patience, desc="Training"):
    """Full training loop with early stopping."""
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-5
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, min_lr=1e-6
    )
    criterion = nn.MSELoss()
    stopper   = EarlyStopping(patience=patience)

    train_ds = TensorDataset(*sequences_to_tensors(X_train, y_train))
    val_ds   = TensorDataset(*sequences_to_tensors(X_val,   y_val))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)

    history = {"train": [], "val": []}

    for epoch in range(epochs):
        tr_loss  = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss = evaluate(model, val_loader, criterion)
        scheduler.step(val_loss)
        history["train"].append(tr_loss)
        history["val"].append(val_loss)

        if (epoch + 1) % 10 == 0:
            log.info(f"  {desc} epoch {epoch+1:3d}/{epochs} | "
                     f"train={tr_loss:.4f} | val={val_loss:.4f} | "
                     f"lr={optimizer.param_groups[0]['lr']:.2e}")

        if stopper(val_loss, model):
            log.info(f"  Early stopping at epoch {epoch+1} | best val={stopper.best_loss:.4f}")
            stopper.restore(model)
            break

    stopper.restore(model)
    return history


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 1 — PRETRAINING ON SOURCE DISTRICTS
# ══════════════════════════════════════════════════════════════════════════════
def pretrain(df, fast=False):
    """
    Train one shared LSTM on all source districts combined.
    Uses 1-week lead for pretraining (model learns the temporal structure).
    """
    log.info("\n" + "="*60)
    log.info("PHASE 1 — PRETRAINING on SOURCE districts")
    log.info("="*60)

    feat_cols    = CFG.FEATURES
    source_dists = df[df["tier"] == "source"]["district"].unique()
    case_scalers = {}
    for dist in df["district"].unique():
        d = df[(df["district"] == dist) & (df["year"] <= CFG.TRAIN_CUTOFF)]
        mu, std = d["cases"].mean(), d["cases"].std() + 1e-8
        case_scalers[dist] = (mu, std)

    # Build sequences from ALL source districts
    X_all, y_all = [], []
    for dist in source_dists:
        ddf = df[df["district"] == dist]
        X, y = build_sequences(ddf, feat_cols, case_scalers, lead=1, split="train")
        if X is not None:
            X_all.append(X)
            y_all.append(y)
            log.info(f"  {dist}: {len(X)} sequences")

    X_all = np.concatenate(X_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)
    log.info(f"Total pretrain sequences: {len(X_all)} from {len(source_dists)} districts")

    # 80/20 train/val split (time-aware: last 20% by index, not random)
    split_idx = int(len(X_all) * 0.8)
    X_tr, X_val = X_all[:split_idx], X_all[split_idx:]
    y_tr, y_val = y_all[:split_idx], y_all[split_idx:]

    # Build model
    model = DengueLSTM(
        input_size=CFG.INPUT_SIZE,
        hidden_size=CFG.HIDDEN_SIZE,
        num_layers=CFG.NUM_LAYERS,
        dropout=CFG.DROPOUT,
        bidirectional=CFG.BIDIRECTIONAL,
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Model parameters: {n_params:,}")

    epochs = CFG.FAST_PRETRAIN_EPOCHS if fast else CFG.PRETRAIN_EPOCHS
    history = train_model(
        model, X_tr, y_tr, X_val, y_val,
        epochs=epochs, lr=CFG.PRETRAIN_LR,
        batch_size=CFG.PRETRAIN_BATCH,
        patience=CFG.PRETRAIN_PATIENCE,
        desc="Pretrain",
    )

    # Save pretrained weights
    pretrain_path = os.path.join(OUT_DIR, "pretrained_lstm.pth")
    torch.save(model.state_dict(), pretrain_path)
    log.info(f"Pretrained weights saved: {pretrain_path}")

    return model, history, case_scalers


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2 — FINE-TUNING ON TARGET DISTRICTS
# ══════════════════════════════════════════════════════════════════════════════
def finetune_and_evaluate(pretrained_model, df, case_scalers, thresholds, fast=False):
    """
    For each target district:
    1. Load pretrained weights
    2. Re-initialise the output FC layer
    3. Fine-tune on the last FINETUNE_YEARS of target training data
    4. Evaluate on test set (2023-2025) at all lead times
    """
    log.info("\n" + "="*60)
    log.info("PHASE 2 — FINE-TUNING on TARGET districts")
    log.info("="*60)

    feat_cols = CFG.FEATURES
    records   = []
    ft_histories = {}

    target_dists = df[df["tier"] == "target"]["district"].unique()
    epochs = CFG.FAST_FINETUNE_EPOCHS if fast else CFG.FINETUNE_EPOCHS

    for dist in target_dists:
        log.info(f"\n  Fine-tuning: {dist}")
        ddf    = df[df["district"] == dist]
        thresh = thresholds[dist]
        mu, std = case_scalers[dist]

        # ── Clone pretrained model ──────────────────────────────────────────
        model = DengueLSTM(
            input_size=CFG.INPUT_SIZE,
            hidden_size=CFG.HIDDEN_SIZE,
            num_layers=CFG.NUM_LAYERS,
            dropout=CFG.DROPOUT,
            bidirectional=CFG.BIDIRECTIONAL,
        ).to(DEVICE)
        model.load_state_dict(pretrained_model.state_dict())
        model.reset_output_layer()

        if CFG.FREEZE_LAYERS:
            model.freeze_lstm()
            log.info(f"    LSTM layers frozen — training output layer only")

        # ── Build fine-tune sequences (last 2 years of training data) ───────
        X_ft, y_ft = build_sequences(ddf, feat_cols, case_scalers,
                                     lead=1, split="finetune")
        if X_ft is None or len(X_ft) < 20:
            log.warning(f"  {dist}: insufficient fine-tune data ({X_ft and len(X_ft)})")
            continue

        log.info(f"    Fine-tune sequences: {len(X_ft)}")

        # Split fine-tune into train/val
        split_idx = max(int(len(X_ft) * 0.8), len(X_ft) - 10)
        X_ftr, X_fval = X_ft[:split_idx], X_ft[split_idx:]
        y_ftr, y_fval = y_ft[:split_idx], y_ft[split_idx:]

        history = train_model(
            model, X_ftr, y_ftr, X_fval, y_fval,
            epochs=epochs, lr=CFG.FINETUNE_LR,
            batch_size=CFG.FINETUNE_BATCH,
            patience=CFG.FINETUNE_PATIENCE,
            desc=f"Finetune-{dist}",
        )
        ft_histories[dist] = history

        # Save fine-tuned weights
        ft_path = os.path.join(OUT_DIR, f"finetuned_{dist.lower().replace(' ','_')}.pth")
        torch.save(model.state_dict(), ft_path)

        # ── Evaluate at all lead times ──────────────────────────────────────
        model.eval()
        for lead in CFG.LEAD_TIMES:
            X_test, y_test_norm = build_sequences(
                ddf, feat_cols, case_scalers, lead=lead, split="test"
            )
            if X_test is None or len(X_test) < 5:
                continue

            X_t = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
            with torch.no_grad():
                y_pred_norm = model(X_t).cpu().numpy()

            # Denormalise predictions and actuals
            y_pred = y_pred_norm * std + mu
            y_true = y_test_norm * std + mu
            y_pred = np.maximum(y_pred, 0)

            # RMSE, MAE, MAPE
            rmse = np.sqrt(np.mean((y_pred - y_true)**2))
            mae  = np.mean(np.abs(y_pred - y_true))
            nz   = y_true > 0
            mape = np.mean(np.abs((y_pred[nz]-y_true[nz])/y_true[nz]))*100 if nz.sum()>0 else np.nan

            # Outbreak detection
            pred_ob = (y_pred > thresh).astype(int)
            true_ob = (y_true > thresh).astype(int)
            if true_ob.sum() > 0:
                f1   = f1_score(true_ob, pred_ob, zero_division=0)
                prec = precision_score(true_ob, pred_ob, zero_division=0)
                rec  = recall_score(true_ob, pred_ob, zero_division=0)
            else:
                f1 = prec = rec = np.nan

            records.append({
                "model": "TransferLSTM", "district": dist, "tier": "target",
                "lead_w": lead, "n_test": len(y_true),
                "rmse": round(rmse, 2), "mae": round(mae, 2),
                "mape": round(mape, 2) if not np.isnan(mape) else np.nan,
                "f1":   round(f1,   3) if not np.isnan(f1)   else np.nan,
                "precision": round(prec, 3) if not np.isnan(prec) else np.nan,
                "recall":    round(rec,  3) if not np.isnan(rec)  else np.nan,
                "threshold": round(thresh, 1),
            })
            log.info(f"    lead={lead}w | RMSE={rmse:.2f} | F1={f1:.3f}")

    return pd.DataFrame(records), ft_histories


# ══════════════════════════════════════════════════════════════════════════════
# PHASE 2B — ZERO-SHOT EVALUATION (no fine-tuning, pretrained model only)
# ══════════════════════════════════════════════════════════════════════════════
def zero_shot_evaluate(pretrained_model, df, case_scalers, thresholds):
    """
    Apply pretrained model to target districts WITHOUT fine-tuning.
    This is the 'zero-shot transfer' — shows what pretraining alone gives.
    Compare: zero-shot vs fine-tuned vs naive transfer vs per-district.
    """
    log.info("\n[Zero-shot evaluation on target districts]")
    feat_cols = CFG.FEATURES
    records   = []

    for dist in df[df["tier"] == "target"]["district"].unique():
        ddf    = df[df["district"] == dist]
        thresh = thresholds[dist]
        mu, std = case_scalers[dist]

        pretrained_model.eval()
        for lead in CFG.LEAD_TIMES:
            X_test, y_test_norm = build_sequences(
                ddf, feat_cols, case_scalers, lead=lead, split="test"
            )
            if X_test is None or len(X_test) < 5:
                continue

            X_t = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
            with torch.no_grad():
                y_pred_norm = pretrained_model(X_t).cpu().numpy()

            y_pred = np.maximum(y_pred_norm * std + mu, 0)
            y_true = y_test_norm * std + mu

            rmse = np.sqrt(np.mean((y_pred - y_true)**2))
            mae  = np.mean(np.abs(y_pred - y_true))

            pred_ob = (y_pred > thresh).astype(int)
            true_ob = (y_true > thresh).astype(int)
            f1   = f1_score(true_ob, pred_ob, zero_division=0) if true_ob.sum()>0 else np.nan
            prec = precision_score(true_ob, pred_ob, zero_division=0) if true_ob.sum()>0 else np.nan
            rec  = recall_score(true_ob, pred_ob, zero_division=0) if true_ob.sum()>0 else np.nan

            records.append({
                "model": "ZeroShotLSTM", "district": dist, "tier": "target",
                "lead_w": lead, "rmse": round(rmse,2), "mae": round(mae,2),
                "f1": round(f1,3) if not np.isnan(f1) else np.nan,
                "precision": round(prec,3) if not np.isnan(prec) else np.nan,
                "recall":    round(rec,3)  if not np.isnan(rec)  else np.nan,
            })

    return pd.DataFrame(records)


# ══════════════════════════════════════════════════════════════════════════════
# VISUALISATIONS
# ══════════════════════════════════════════════════════════════════════════════
def plot_training_curves(pretrain_history, ft_histories):
    """Loss curves for pretraining and per-district fine-tuning."""
    n_ft = len(ft_histories)
    fig, axes = plt.subplots(1, n_ft + 1, figsize=(4*(n_ft+1), 4))
    if n_ft == 0:
        axes = [axes]

    # Pretraining curve
    ax = axes[0]
    ax.plot(pretrain_history["train"], lw=1.5, color="#1D3557", label="Train loss")
    ax.plot(pretrain_history["val"],   lw=1.5, color="#E63946", label="Val loss")
    ax.set_title("Pretraining (Source Districts)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.legend()

    # Fine-tuning curves
    for ax, (dist, hist) in zip(axes[1:], ft_histories.items()):
        ax.plot(hist["train"], lw=1.5, color="#2A9D8F", label="Train")
        ax.plot(hist["val"],   lw=1.5, color="#F4A261", label="Val")
        ax.set_title(f"Fine-tune: {dist}", fontweight="bold", color=TIER_COLORS["target"])
        ax.set_xlabel("Epoch")
        ax.legend()

    plt.suptitle("LSTM Training Curves — Pretrain + Fine-tune", fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "lstm_training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved: {path}")


def plot_comparison(transfer_results, baseline_csv=None):
    """
    Compare TransferLSTM vs baseline models on target districts.
    Loads baseline results if CSV exists.
    """
    # Try to load baseline results
    all_dfs = [transfer_results]
    baseline_path = os.path.join(BASE_DIR, "outputs", "baseline", "baseline_all_results.csv")
    if baseline_csv:
        baseline_path = baseline_csv
    if os.path.exists(baseline_path):
        bl = pd.read_csv(baseline_path)
        bl_target = bl[bl["tier"] == "target"]
        all_dfs.append(bl_target)
        log.info(f"Loaded baseline results: {len(bl_target)} rows")
    else:
        log.warning("Baseline results not found — showing transfer results only")

    combined = pd.concat(all_dfs, ignore_index=True)

    # Aggregate by model + lead
    summary = combined.groupby(["model", "lead_w"]).agg(
        mean_rmse=("rmse", "mean"),
        mean_f1=("f1", "mean"),
    ).reset_index()

    MODEL_COLORS = {
        "TransferLSTM":  "#2A9D8F",
        "ZeroShotLSTM":  "#4CC9F0",
        "XGBoost":       "#E63946",
        "NaiveTransfer": "#F4A261",
        "Persistence":   "#888888",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, (metric, label) in zip(axes, [("mean_rmse","RMSE"), ("mean_f1","Outbreak F1")]):
        for model in summary["model"].unique():
            sub = summary[summary["model"] == model].sort_values("lead_w")
            if sub.empty:
                continue
            ax.plot(sub["lead_w"], sub[metric],
                    marker="o", lw=2.2, ms=7,
                    color=MODEL_COLORS.get(model, "gray"),
                    label=model,
                    zorder=5 if "LSTM" in model else 3)

        ax.set_title(f"Target Districts — {label}", fontweight="bold",
                     color=TIER_COLORS["target"])
        ax.set_xlabel("Forecast Lead Time (weeks)")
        ax.set_ylabel(label)
        ax.set_xticks(CFG.LEAD_TIMES)
        ax.legend(fontsize=9)
        if metric == "mean_f1":
            ax.set_ylim(0, 1)
            ax.axhline(0.5, color="gray", lw=0.8, ls="--", alpha=0.5)

    fig.suptitle("Transfer Learning LSTM vs Baseline Models\n(Target Districts — Lower RMSE, Higher F1 = Better)",
                 fontweight="bold", y=1.03)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "lstm_vs_baselines.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved: {path}")


def plot_district_predictions(pretrained_model, finetuned_models_dict,
                               df, case_scalers, thresholds):
    """
    Actual vs predicted for all 6 target districts (2023-2025, 1-week lead).
    Shows pretrained (zero-shot) vs fine-tuned side by side.
    """
    target_dists = df[df["tier"] == "target"]["district"].unique()
    feat_cols    = CFG.FEATURES
    n = len(target_dists)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=False)
    axes = axes.flatten()

    for ax, dist in zip(axes, target_dists):
        ddf    = df[df["district"] == dist]
        thresh = thresholds[dist]
        mu, std = case_scalers[dist]

        X_test, y_norm = build_sequences(ddf, feat_cols, case_scalers,
                                          lead=1, split="test")
        if X_test is None:
            continue

        X_t     = torch.tensor(X_test, dtype=torch.float32).to(DEVICE)
        y_true  = y_norm * std + mu
        dates   = ddf[ddf["year"] > CFG.TRAIN_CUTOFF]["week_start"].values[CFG.SEQ_LEN:]

        # Zero-shot (pretrained only)
        pretrained_model.eval()
        with torch.no_grad():
            zs_pred = np.maximum(pretrained_model(X_t).cpu().numpy() * std + mu, 0)

        # Fine-tuned
        ft_pred = None
        if dist in finetuned_models_dict:
            finetuned_models_dict[dist].eval()
            with torch.no_grad():
                ft_pred = np.maximum(
                    finetuned_models_dict[dist](X_t).cpu().numpy() * std + mu, 0
                )

        ax.plot(dates[:len(y_true)], y_true, lw=1.5, color="black",
                label="Actual", zorder=5)
        ax.plot(dates[:len(zs_pred)], zs_pred, lw=1.2, color="#4CC9F0",
                ls="--", label="Zero-shot LSTM", alpha=0.8)
        if ft_pred is not None:
            ax.plot(dates[:len(ft_pred)], ft_pred, lw=1.5, color="#2A9D8F",
                    label="Fine-tuned LSTM", alpha=0.9)

        ax.axhline(thresh, color="red", lw=0.8, ls=":", alpha=0.6,
                   label=f"Outbreak ({thresh:.0f})")
        ax.set_title(dist, fontweight="bold", color=TIER_COLORS["target"])
        ax.set_ylabel("Cases/week")
        ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x,_: f"{x:.0f}"))
        ax.legend(fontsize=7)

    # Hide empty axes if fewer than 6 districts
    for ax in axes[n:]:
        ax.set_visible(False)

    plt.suptitle("Transfer LSTM: Actual vs Predicted — Target Districts (2023-2025, 1w lead)",
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "lstm_target_predictions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Saved: {path}")


# ══════════════════════════════════════════════════════════════════════════════
# RESULTS TABLE
# ══════════════════════════════════════════════════════════════════════════════
def print_results_table(transfer_df, zeroshot_df):
    """Print full comparison table for the IEEE paper."""
    # Load baselines if available
    baseline_path = os.path.join(BASE_DIR, "outputs", "baseline", "baseline_all_results.csv")
    all_parts = [transfer_df, zeroshot_df]
    if os.path.exists(baseline_path):
        bl = pd.read_csv(baseline_path)
        all_parts.append(bl[bl["tier"] == "target"])

    combined = pd.concat(all_parts, ignore_index=True)
    summary  = combined.groupby(["model", "lead_w"]).agg(
        mean_rmse=("rmse",  "mean"),
        mean_f1=("f1",      "mean"),
        mean_prec=("precision", "mean"),
        mean_rec=("recall",     "mean"),
        mean_mae=("mae",        "mean"),
    ).round(3).reset_index()

    print("\n" + "="*75)
    print("TRANSFER LEARNING RESULTS — TABLE FOR IEEE PAPER (Target Districts)")
    print("="*75)
    print(f"{'Model':<18} {'Lead':>5}  {'RMSE':>8}  {'MAE':>8}  "
          f"{'F1':>6}  {'Prec':>6}  {'Recall':>6}")
    print("-"*75)

    model_order = ["Persistence", "XGBoost", "NaiveTransfer",
                   "ZeroShotLSTM", "TransferLSTM"]
    for model in model_order:
        sub = summary[summary["model"] == model].sort_values("lead_w")
        if sub.empty:
            continue
        for _, row in sub.iterrows():
            marker = " <-- OURS" if model == "TransferLSTM" else ""
            print(f"{model:<18} {int(row['lead_w']):>4}w  "
                  f"{row['mean_rmse']:>8.2f}  {row['mean_mae']:>8.2f}  "
                  f"{row['mean_f1']:>6.3f}  {row['mean_prec']:>6.3f}  "
                  f"{row['mean_rec']:>6.3f}{marker}")
        print()

    print("="*75)

    # Improvement summary
    bl_xgb = summary[(summary["model"]=="XGBoost")      & (summary["lead_w"]==1)]
    tl     = summary[(summary["model"]=="TransferLSTM") & (summary["lead_w"]==1)]
    if not bl_xgb.empty and not tl.empty:
        rmse_imp = (bl_xgb["mean_rmse"].values[0] - tl["mean_rmse"].values[0]) \
                   / bl_xgb["mean_rmse"].values[0] * 100
        f1_imp   = (tl["mean_f1"].values[0] - bl_xgb["mean_f1"].values[0]) \
                   / bl_xgb["mean_f1"].values[0] * 100
        print(f"\nTransferLSTM vs XGBoost per-district (1-week lead, target districts):")
        print(f"  RMSE improvement: {rmse_imp:+.1f}%")
        print(f"  F1 improvement:   {f1_imp:+.1f}%")
    print("="*75)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="DengueTransfer-LK — Transfer LSTM")
    parser.add_argument("--fast",           action="store_true",
                        help="Fast mode: fewer epochs (test run)")
    parser.add_argument("--load-pretrained",action="store_true",
                        help="Load saved pretrained weights, skip pretraining")
    parser.add_argument("--freeze-lstm",    action="store_true",
                        help="Freeze LSTM layers during fine-tuning")
    args = parser.parse_args()

    if args.freeze_lstm:
        CFG.FREEZE_LAYERS = True

    log.info("=" * 60)
    log.info("DengueTransfer-LK  |  Tier C: Transfer Learning LSTM")
    log.info(f"Device: {DEVICE} | Fast: {args.fast} | "
             f"Load pretrained: {args.load_pretrained}")
    log.info("=" * 60)

    # ── Load data ─────────────────────────────────────────────────────────────
    df, scalers, case_scalers, thresholds = load_and_prepare(fast=args.fast)

    # ── Phase 1: Pretrain ─────────────────────────────────────────────────────
    pretrain_path = os.path.join(OUT_DIR, "pretrained_lstm.pth")

    if args.load_pretrained and os.path.exists(pretrain_path):
        log.info("Loading saved pretrained weights...")
        pretrained_model = DengueLSTM(
            input_size=CFG.INPUT_SIZE,
            hidden_size=CFG.HIDDEN_SIZE,
            num_layers=CFG.NUM_LAYERS,
            dropout=CFG.DROPOUT,
        ).to(DEVICE)
        pretrained_model.load_state_dict(
            torch.load(pretrain_path, map_location=DEVICE)
        )
        pretrain_history = {"train": [0], "val": [0]}  # placeholder
    else:
        pretrained_model, pretrain_history, case_scalers = pretrain(df, fast=args.fast)

    # ── Zero-shot eval ────────────────────────────────────────────────────────
    zeroshot_df = zero_shot_evaluate(pretrained_model, df, case_scalers, thresholds)
    zeroshot_df.to_csv(os.path.join(OUT_DIR, "results_zeroshot.csv"), index=False)

    # ── Phase 2: Fine-tune + evaluate ─────────────────────────────────────────
    transfer_df, ft_histories = finetune_and_evaluate(
        pretrained_model, df, case_scalers, thresholds, fast=args.fast
    )
    transfer_df.to_csv(os.path.join(OUT_DIR, "results_transfer_lstm.csv"), index=False)

    # ── Save fine-tuned models dict for plotting ───────────────────────────────
    finetuned_dict = {}
    target_dists   = df[df["tier"] == "target"]["district"].unique()
    for dist in target_dists:
        ft_path = os.path.join(OUT_DIR, f"finetuned_{dist.lower().replace(' ','_')}.pth")
        if os.path.exists(ft_path):
            m = DengueLSTM(
                input_size=CFG.INPUT_SIZE,
                hidden_size=CFG.HIDDEN_SIZE,
                num_layers=CFG.NUM_LAYERS,
                dropout=CFG.DROPOUT,
            ).to(DEVICE)
            m.load_state_dict(torch.load(ft_path, map_location=DEVICE))
            finetuned_dict[dist] = m

    # ── Figures ───────────────────────────────────────────────────────────────
    log.info("\n[Generating figures...]")
    plot_training_curves(pretrain_history, ft_histories)
    plot_comparison(transfer_df)
    plot_district_predictions(pretrained_model, finetuned_dict,
                               df, case_scalers, thresholds)

    # ── Results table ─────────────────────────────────────────────────────────
    print_results_table(transfer_df, zeroshot_df)

    # ── Save config ───────────────────────────────────────────────────────────
    config_out = {
        "hidden_size":   CFG.HIDDEN_SIZE,
        "num_layers":    CFG.NUM_LAYERS,
        "dropout":       CFG.DROPOUT,
        "seq_len":       CFG.SEQ_LEN,
        "input_size":    CFG.INPUT_SIZE,
        "features":      CFG.FEATURES,
        "pretrain_epochs": CFG.PRETRAIN_EPOCHS,
        "finetune_epochs": CFG.FINETUNE_EPOCHS,
        "train_cutoff":  CFG.TRAIN_CUTOFF,
        "lead_times":    CFG.LEAD_TIMES,
        "device":        str(DEVICE),
    }
    with open(os.path.join(OUT_DIR, "model_config.json"), "w") as f:
        json.dump(config_out, f, indent=2)

    log.info("\n" + "="*60)
    log.info("TRANSFER LSTM COMPLETE")
    log.info(f"  Weights:  {OUT_DIR}/")
    log.info(f"  Results:  {OUT_DIR}/results_transfer_lstm.csv")
    log.info(f"  Figures:  {FIG_DIR}/lstm_*.png")
    log.info("="*60)


if __name__ == "__main__":
    main()