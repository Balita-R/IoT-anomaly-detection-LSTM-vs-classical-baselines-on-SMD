"""
train.py -- for SMD (machine-1-3), 38 features, multivariate windows.



Usage:
    python train.py --seed 42
    python train.py --seed 123 --out results/scores_seed123.npz
"""
import argparse
import json
import time
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from data_utils import load_smd, carve_validation_windows, make_windows, window_labels
from lstm_model import LSTMAutoencoder, train_autoencoder, reconstruction_errors
from baselines import (
    fit_isolation_forest, score_isolation_forest,
    fit_one_class_svm, score_one_class_svm,
)
from evaluation import threshold_from_train_scores

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--out", type=str, default="results/scores.npz")
parser.add_argument("--meta_out", type=str, default="results/train_meta.json")
parser.add_argument("--threshold_k", type=float, default=3.0)
parser.add_argument("--window_size", type=int, default=30)
parser.add_argument("--val_frac", type=float, default=0.2)
args = parser.parse_args()

BATCH_SIZE = 64
EPOCHS = 15
SEED = args.seed
WINDOW_SIZE = args.window_size
N_FEATURES = 38

torch.manual_seed(SEED)
np.random.seed(SEED)


def to_loader(windows, batch_size, shuffle):
    tensor = torch.tensor(windows, dtype=torch.float32)
    ds = TensorDataset(tensor)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def main():
    t0 = time.time()
    train_full, test, test_labels_raw = load_smd()

    print(f"train_full={train_full.shape}  test={test.shape}")
    print(f"test anomaly rate (point-level): {test_labels_raw.mean():.4f}")

    # Normalize using the WHOLE official training file's stats.
    # A variance floor guards against near-constant metrics (18
    # of 38 features have std < 0.01 in this data) blowing up after
    # standardization -- see decision log for how this was caught.
    STD_FLOOR = 0.01
    mu = train_full.mean(axis=0, keepdims=True)
    sigma = train_full.std(axis=0, keepdims=True)
    sigma = np.maximum(sigma, STD_FLOOR)

    train_norm = (train_full - mu) / sigma
    test_norm = (test - mu) / sigma

    # Window FIRST (so every window is 30 genuinely contiguous timesteps),
    # THEN split into train/val at the window level -- see
    # carve_validation_windows() docstring for why this order matters.
    all_train_windows = make_windows(train_norm, WINDOW_SIZE)
    train_w, val_w = carve_validation_windows(
        all_train_windows, val_frac=args.val_frac, seed=SEED, shuffle=True
    )
    test_w = make_windows(test_norm, WINDOW_SIZE)
    test_labels = window_labels(test_labels_raw, WINDOW_SIZE)

    print(f"windows: train={train_w.shape} val={val_w.shape} test={test_w.shape}")
    print(f"test window-level anomaly rate: {test_labels.mean():.4f}")

    # ---- LSTM autoencoder ----
    train_loader = to_loader(train_w, BATCH_SIZE, shuffle=True)
    val_loader = to_loader(val_w, BATCH_SIZE, shuffle=False)
    test_loader = to_loader(test_w, BATCH_SIZE, shuffle=False)
    train_scoring_loader = to_loader(train_w, BATCH_SIZE, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    model = LSTMAutoencoder(window_size=WINDOW_SIZE, n_features=N_FEATURES)

    # VRAM profiling 

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    lstm_start = time.time()
    history = train_autoencoder(model, train_loader, val_loader, epochs=EPOCHS, device=device)
    lstm_train_seconds = time.time() - lstm_start

    peak_vram_mb = (torch.cuda.max_memory_allocated() / 1e6) if device == "cuda" else None

    lstm_train_scores = reconstruction_errors(model, train_scoring_loader, device=device)
    lstm_test_scores = reconstruction_errors(model, test_loader, device=device)
    torch.save(model.state_dict(), "results/lstm_autoencoder.pt")

    # ---- Baselines (seed passed through to Isolation Forest) ----
    if_start = time.time()
    if_model, if_scaler = fit_isolation_forest(train_w, random_state=SEED)
    if_train_seconds = time.time() - if_start
    if_train_scores = score_isolation_forest(if_model, if_scaler, train_w)
    if_test_scores = score_isolation_forest(if_model, if_scaler, test_w)

    svm_start = time.time()
    svm_model, svm_scaler = fit_one_class_svm(train_w)
    svm_train_seconds = time.time() - svm_start
    svm_train_scores = score_one_class_svm(svm_model, svm_scaler, train_w)
    svm_test_scores = score_one_class_svm(svm_model, svm_scaler, test_w)

    # ---- Thresholds derived from TRAINING scores ----
    thresholds = {
        "lstm": threshold_from_train_scores(lstm_train_scores, k=args.threshold_k),
        "isolation_forest": threshold_from_train_scores(if_train_scores, k=args.threshold_k),
        "one_class_svm": threshold_from_train_scores(svm_train_scores, k=args.threshold_k),
    }

    np.savez(
        args.out,
        lstm_scores=lstm_test_scores,
        if_scores=if_test_scores,
        svm_scores=svm_test_scores,
        lstm_train_scores=lstm_train_scores,
        if_train_scores=if_train_scores,
        svm_train_scores=svm_train_scores,
        test_labels=test_labels,
    )

    meta = {
        "dataset": "SMD machine-1-3",
        "n_features": N_FEATURES,
        "n_model_parameters": sum(p.numel() for p in model.parameters()),
        "mixed_precision_used": False,
        "mixed_precision_applicable": False,  # model has ~19K params, far under the 1B threshold
        "gradient_checkpointing_used": False,
        "gradient_checkpointing_applicable": False,  # batch never exceeds available memory at this scale
        "peak_vram_mb": peak_vram_mb,
        "window_size": WINDOW_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "seed": SEED,
        "val_frac": args.val_frac,
        "threshold_k": args.threshold_k,
        "thresholds": thresholds,
        "device": device,
        "lstm_train_seconds": lstm_train_seconds,
        "isolation_forest_train_seconds": if_train_seconds,
        "one_class_svm_train_seconds": svm_train_seconds,
        "n_train_windows": int(train_w.shape[0]),
        "n_val_windows": int(val_w.shape[0]),
        "n_test_windows": int(test_w.shape[0]),
        "test_point_anomaly_rate": float(test_labels_raw.mean()),
        "test_window_anomaly_rate": float(test_labels.mean()),
        "train_loss_history": history["train_loss"],
        "val_loss_history": history["val_loss"],
        "total_runtime_seconds": time.time() - t0,
    }
    with open(args.meta_out, "w") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps({k: v for k, v in meta.items() if k not in
                       ("train_loss_history", "val_loss_history")}, indent=2))
    print(f"Saved: {args.out}, {args.meta_out}, results/lstm_autoencoder.pt")


if __name__ == "__main__":
    main()