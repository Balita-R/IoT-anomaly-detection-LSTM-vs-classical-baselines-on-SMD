"""
evaluate.py -- v2. Loads results/scores.npz AND results/train_meta.json
computes final metrics,
and saves figures.

Usage:
    python evaluate.py
    python evaluate.py --scores results/scores.npz --meta results/train_meta.json
"""
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from evaluation import evaluate_scores_with_pa, threshold_sensitivity_k

parser = argparse.ArgumentParser()
parser.add_argument("--scores", type=str, default="results/scores.npz")
parser.add_argument("--meta", type=str, default="results/train_meta.json")
args = parser.parse_args()

MODELS = {
    "LSTM Autoencoder": ("lstm_scores", "lstm_train_scores", "lstm"),
    "Isolation Forest": ("if_scores", "if_train_scores", "isolation_forest"),
    "One-Class SVM": ("svm_scores", "svm_train_scores", "one_class_svm"),
}


def main():
    data = np.load(args.scores)
    meta = json.load(open(args.meta))
    thresholds = meta["thresholds"]
    labels = data["test_labels"]

    main_results = {}
    sensitivity_rows = []

    for name, (test_key, train_key, thr_key) in MODELS.items():
        test_scores = data[test_key]
        train_scores = data[train_key]
        thr = thresholds[thr_key]
        res = evaluate_scores_with_pa(test_scores, labels, thr)
        main_results[name] = res
        print(f"{name}: F1={res['f1']:.3f} (raw) / {res['f1_pa']:.3f} (PA)   "
              f"AUC-ROC={res['auc_roc']:.3f}")

        for row in threshold_sensitivity_k(train_scores, test_scores, labels):
            row["model"] = name
            sensitivity_rows.append(row)

    with open("results/metrics.json", "w") as f:
        json.dump(main_results, f, indent=2)

    table = pd.DataFrame(main_results).T
    table.to_csv("results/metrics_table.csv")
    print("\n=== Summary table: raw (unadjusted) vs. PA (point-adjusted) ===")
    print("NOTE: PA here is adapted to operate at the window level -- see")
    print("evaluation.py's point_adjust() docstring before citing these numbers.\n")
    print(table[["f1", "f1_pa", "precision", "precision_pa",
                 "recall", "recall_pa", "auc_roc",
                 "false_alarm_rate_per_1000", "false_alarm_rate_per_1000_pa"]])

    sens_df = pd.DataFrame(sensitivity_rows)
    sens_df.to_csv("results/threshold_sensitivity.csv", index=False)

    # ---- Figure 1: F1 comparison, raw vs. PA, grouped bars ----
    plt.figure(figsize=(6, 4))
    names = list(main_results.keys())
    x = np.arange(len(names))
    width = 0.35
    f1_raw = [main_results[n]["f1"] for n in names]
    f1_pa = [main_results[n]["f1_pa"] for n in names]
    plt.bar(x - width/2, f1_raw, width, label="Raw F1", color="#4C72B0")
    plt.bar(x + width/2, f1_pa, width, label="Point-Adjusted F1", color="#DD8452")
    plt.xticks(x, names, rotation=15)
    plt.ylabel("F1-score")
    plt.title("Raw vs. Point-Adjusted F1 by Model")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/fig1_f1_comparison.png", dpi=150)
    plt.close()

    # ---- Figure 2: Threshold sensitivity across k ----
    plt.figure(figsize=(6, 4))
    for name in names:
        sub = sens_df[sens_df["model"] == name]
        plt.plot(sub["k"], sub["f1"], marker="o", label=name)
    plt.xlabel("k (threshold = train mean + k*std)")
    plt.ylabel("F1-score")
    plt.title("F1 Sensitivity to Threshold Choice")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/fig2_threshold_sensitivity.png", dpi=150)
    plt.close()

    # ---- Figure 3: False alarm rate comparison ----
    plt.figure(figsize=(5, 4))
    fars = [main_results[n]["false_alarm_rate_per_1000"] for n in names]
    plt.bar(names, fars, color=["#4C72B0", "#DD8452", "#55A868"])
    plt.ylabel("False alarms per 1,000 observations")
    plt.title("False Alarm Rate by Model")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig("results/fig3_false_alarm_rate.png", dpi=150)
    plt.close()

    print("\nSaved: results/metrics.json, results/metrics_table.csv, "
          "results/threshold_sensitivity.csv, results/fig1-3 *.png")


if __name__ == "__main__":
    main()
