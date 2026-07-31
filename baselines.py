"""
baselines.py
Classical ML baselines for comparison against the LSTM autoencoder.
Both operate on flattened windows (window_size features per sample) since
they have no notion of sequence order.
"""
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler


def flatten_windows(windows):
    return windows.reshape(windows.shape[0], -1)


def fit_isolation_forest(train_windows, contamination=0.05, random_state=42):
    X = flatten_windows(train_windows)
    scaler = StandardScaler().fit(X)
    model = IsolationForest(contamination=contamination, random_state=random_state)
    model.fit(scaler.transform(X))
    return model, scaler


def score_isolation_forest(model, scaler, windows):
    X = scaler.transform(flatten_windows(windows))
    # decision_function: higher = more normal. Flip sign so higher = more anomalous,
    return -model.decision_function(X)


def fit_one_class_svm(train_windows, nu=0.05, gamma="scale"):
    X = flatten_windows(train_windows)
    scaler = StandardScaler().fit(X)
    model = OneClassSVM(nu=nu, gamma=gamma, kernel="rbf")
    model.fit(scaler.transform(X))
    return model, scaler


def score_one_class_svm(model, scaler, windows):
    X = scaler.transform(flatten_windows(windows))
    return -model.decision_function(X)
