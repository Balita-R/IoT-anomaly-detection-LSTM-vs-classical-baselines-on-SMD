"""
evaluation.py
Metrics for imbalanced anomaly detection.

"""
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score


def threshold_from_train_scores(train_scores, k=3.0):
    """Threshold = mean + k*std of the TRAINING score distribution.
    This is the standard unsupervised rule of thumb for anomaly detection"""
    return float(train_scores.mean() + k * train_scores.std())


def evaluate_scores(scores, labels, threshold):
    preds = (scores >= threshold).astype(int)
    f1 = f1_score(labels, preds, zero_division=0)
    precision = precision_score(labels, preds, zero_division=0)
    recall = recall_score(labels, preds, zero_division=0)
    try:
        auc = roc_auc_score(labels, scores)
    except ValueError:
        auc = float("nan")
    false_positives = int(((preds == 1) & (labels == 0)).sum())
    far_per_1000 = 1000 * false_positives / max(1, len(labels))
    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "auc_roc": auc,
        "false_alarm_rate_per_1000": far_per_1000,
        "threshold": float(threshold),
    }


def point_adjust(preds, labels):
    """Applies the Point Adjustment (PA) protocol (Xu et al., 2018), Adapted 
    to operate at the WINDOW level rather than the raw per-timestep
    level. This pipeline's finest granularity is already the window (each
    window collapses 30 raw timesteps into one label via the "any point
    anomalous" rule in window_labels()), so PA is applied to contiguous runs
    of anomalous WINDOWS, not contiguous runs of raw timesteps. 

    """
    preds = np.asarray(preds, dtype=int).copy()
    labels = np.asarray(labels, dtype=int)
    n = len(labels)
    i = 0
    while i < n:
        if labels[i] == 1:
            j = i
            while j < n and labels[j] == 1:
                j += 1
            if preds[i:j].any():
                preds[i:j] = 1
            i = j
        else:
            i += 1
    return preds


def evaluate_scores_with_pa(scores, labels, threshold):
    """Returns both the raw metrics and the point-adjusted (PA)
    metrics for the same scores/threshold, clearly separated with a _pa
    suffix. 

    Note: AUC-ROC is threshold-independent and computed on continuous
    scores, not binarized predictions 
    """
    preds = (scores >= threshold).astype(int)
    raw = evaluate_scores(scores, labels, threshold)

    pa_preds = point_adjust(preds, labels)
    pa_f1 = f1_score(labels, pa_preds, zero_division=0)
    pa_precision = precision_score(labels, pa_preds, zero_division=0)
    pa_recall = recall_score(labels, pa_preds, zero_division=0)
    pa_false_positives = int(((pa_preds == 1) & (labels == 0)).sum())
    pa_far_per_1000 = 1000 * pa_false_positives / max(1, len(labels))

    raw["f1_pa"] = pa_f1
    raw["precision_pa"] = pa_precision
    raw["recall_pa"] = pa_recall
    raw["false_alarm_rate_per_1000_pa"] = pa_far_per_1000
    return raw


def threshold_sensitivity_k(train_scores, test_scores, test_labels, ks=(1.0, 2.0, 3.0, 4.0)):
    """Report F1 across several k values (instead of test percentiles, to
    stay consistent with the train-based thresholding approach)."""
    rows = []
    for k in ks:
        thr = threshold_from_train_scores(train_scores, k=k)
        res = evaluate_scores(test_scores, test_labels, thr)
        res["k"] = k
        rows.append(res)
    return rows
