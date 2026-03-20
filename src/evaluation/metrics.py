import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def load_data(path):
    print(f"Loading dataset from {path}")
    return pd.read_csv(path)


def compute_metrics(y_true, y_pred):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
    }
    return metrics


def plot_confusion_matrix(y_true, y_pred, labels, save_path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels
    )

    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)   
    plt.close()

    print(f"Confusion matrix saved to {save_path}")


def save_metrics(metrics, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"Metrics saved to {path}")


def main():
    data_path = "data/processed/clinical_notes_classified.csv"
    metrics_path = "reports/evaluation_metrics.json"
    cm_path = "reports/confusion_matrix.png"

    df = load_data(data_path)

    y_true = df["true_label"]
    y_pred = df["predicted_label"]

    labels = sorted(list(set(y_true)))

    # Compute metrics
    metrics = compute_metrics(y_true, y_pred)
    print("\n=== Overall Metrics ===")
    print(metrics)

    # Classification report
    print("\n=== Classification Report ===")
    report = classification_report(y_true, y_pred)
    print(report)

    # Confusion matrix
    plot_confusion_matrix(y_true, y_pred, labels, cm_path)

    # Save metrics
    save_metrics(metrics, metrics_path)


if __name__ == "__main__":
    main()