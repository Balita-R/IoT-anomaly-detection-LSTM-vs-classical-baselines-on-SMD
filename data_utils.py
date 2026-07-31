"""
data_utils.py -- v3, rewritten for the SMD (Server Machine Dataset) format.

"""
import numpy as np

TRAIN_FILE = "data/machine-1-3_train.txt"
TEST_FILE = "data/machine-1-3_test.txt"
TEST_LABEL_FILE = "data/machine-1-3_test_label.txt"


def load_smd():
    """Returns (train_full, test, test_labels) as numpy arrays.
    train_full: (n_train_timesteps, 38) -- SMD's official training split.
    test:       (n_test_timesteps, 38)  -- SMD's official test split.
    test_labels:(n_test_timesteps,)     -- 0/1 ground truth for test only.
    (SMD provides no labels for the training split -- it is assumed
    normal by the benchmark's own protocol.)
    """
    train_full = np.loadtxt(TRAIN_FILE, delimiter=",")
    test = np.loadtxt(TEST_FILE, delimiter=",")
    test_labels = np.loadtxt(TEST_LABEL_FILE, delimiter=",").astype(int)
    assert test.shape[0] == test_labels.shape[0], \
        "test data and test labels have mismatched lengths"
    return train_full, test, test_labels


def carve_validation_windows(windows, val_frac=0.2, seed=42, shuffle=True):
    """
    Split an array of already-built windows into train/val.
    """
    n = windows.shape[0]
    n_val = int(n * val_frac)
    if shuffle:
        rng = np.random.RandomState(seed)
        idx = rng.permutation(n)
        val_idx, train_idx = idx[:n_val], idx[n_val:]
    else:
        train_idx = np.arange(0, n - n_val)
        val_idx = np.arange(n - n_val, n)
    return windows[train_idx], windows[val_idx]


def make_windows(values_2d, window_size=30, stride=1):
    """Sliding windows over a (n_timesteps, n_features) array.
    Returns shape (n_windows, window_size, n_features)."""
    values_2d = np.asarray(values_2d, dtype=np.float32)
    n = values_2d.shape[0]
    windows = []
    for start in range(0, n - window_size + 1, stride):
        windows.append(values_2d[start:start + window_size, :])
    return np.stack(windows)


def window_labels(labels_1d, window_size=30, stride=1):
    """A window is labeled anomalous if ANY point inside it is anomalous
   """
    labels_1d = np.asarray(labels_1d)
    n = len(labels_1d)
    out = []
    for start in range(0, n - window_size + 1, stride):
        out.append(int(labels_1d[start:start + window_size].max()))
    return np.array(out)
