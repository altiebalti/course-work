import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.special
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    accuracy_score,
)

from src.data import LABEL_NAMES, NUM_LABELS


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
        "f1_weighted": f1_score(labels, preds, average="weighted"),
    }


def print_report(y_true, y_pred, title="Classification Report"):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(classification_report(
        y_true, y_pred,
        target_names=list(LABEL_NAMES.values()),
        digits=3,
    ))


def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", save_path=None):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=list(LABEL_NAMES.values()))

    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(cmap="Blues", ax=ax)
    ax.set_title(title)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_label_distribution(dataset, split="train", title=None):
    labels = dataset[split]["label"]
    counts = {}
    for l in labels:
        name = LABEL_NAMES[l]
        counts[name] = counts.get(name, 0) + 1

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["steelblue", "mediumseagreen", "salmon", "darkorange", "mediumpurple", "gold"]
    bars = ax.bar(counts.keys(), counts.values(), color=colors[:len(counts)])
    ax.set_ylabel("Count")
    ax.set_title(title or f"Label Distribution ({split})")

    for bar, count in zip(bars, counts.values()):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                str(count), ha="center", va="bottom")

    plt.tight_layout()
    plt.show()


def plot_label_distributions_comparison(datasets_dict, split="train", save_path=None):
    label_names = list(LABEL_NAMES.values())
    data = {}
    for name, ds in datasets_dict.items():
        labels = ds[split]["label"]
        counts = [0] * NUM_LABELS
        for l in labels:
            counts[l] += 1
        total = len(labels)
        data[name] = [c / total for c in counts]

    df = pd.DataFrame(data, index=label_names)
    ax = df.plot(kind="bar", figsize=(10, 6), width=0.8)
    ax.set_ylabel("Proportion")
    ax.set_title(f"Label Distribution Comparison ({split})")
    ax.legend(title="Dataset")
    plt.xticks(rotation=0)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def compare_results(results_dict, metric="f1_macro"):
    fig, ax = plt.subplots(figsize=(10, 6))
    names = list(results_dict.keys())
    values = list(results_dict.values())

    bars = ax.barh(names, values, color="steelblue")
    ax.set_xlabel(metric)
    ax.set_xlim(0, 1)
    ax.set_title(f"Model Comparison — {metric}")

    for bar, val in zip(bars, values):
        ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center")

    plt.tight_layout()
    plt.show()


def build_cross_validation_table(results_matrix, dataset_names, metric="f1_macro"):
    rows = []
    for train_ds in dataset_names:
        row = {}
        for test_ds in dataset_names:
            val = results_matrix[train_ds][test_ds]
            row[test_ds] = val if not isinstance(val, dict) else val.get(metric)
        rows.append(row)

    df = pd.DataFrame(rows, index=dataset_names, columns=dataset_names)
    df.index.name = "Train \\ Test"
    return df


def plot_soft_correlation_matrix(probs, labels, title="Soft Probability Correlation", save_path=None):
    num_classes = probs.shape[1]
    matrix = np.zeros((num_classes, num_classes))

    for true_class in range(num_classes):
        mask = labels == true_class
        if mask.sum() > 0:
            matrix[true_class] = probs[mask].mean(axis=0)

    label_names = list(LABEL_NAMES.values())
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(label_names, rotation=45, ha="right")
    ax.set_yticklabels(label_names)
    ax.set_xlabel("Predicted class (avg probability)")
    ax.set_ylabel("True class")
    ax.set_title(title)

    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center",
                    color="white" if matrix[i, j] > 0.5 else "black")

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

    return matrix


def plot_confidence_distribution(probs, labels, title="Confidence Distribution", save_path=None):
    preds = np.argmax(probs, axis=-1)
    confidences = np.max(probs, axis=-1)
    correct = preds == labels

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(confidences, bins=50, color="steelblue", edgecolor="white", alpha=0.8)
    axes[0].set_xlabel("Max Probability (Confidence)")
    axes[0].set_ylabel("Count")
    axes[0].set_title(f"{title} — Overall")
    axes[0].axvline(x=np.mean(confidences), color="red", linestyle="--",
                     label=f"Mean={np.mean(confidences):.3f}")
    axes[0].legend()

    axes[1].hist(confidences[correct], bins=50, alpha=0.6, label="Correct", color="mediumseagreen")
    axes[1].hist(confidences[~correct], bins=50, alpha=0.6, label="Incorrect", color="salmon")
    axes[1].set_xlabel("Max Probability (Confidence)")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"{title} — Correct vs Incorrect")
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_confidence_threshold_curve(probs, labels, title="Confidence Threshold Analysis", save_path=None):
    """Accuracy and coverage as a function of confidence threshold."""
    preds = np.argmax(probs, axis=-1)
    confidences = np.max(probs, axis=-1)

    thresholds = np.arange(0.20, 1.0, 0.01)
    accuracies = []
    coverages = []

    for t in thresholds:
        mask = confidences >= t
        coverages.append(mask.mean())
        if mask.sum() > 0:
            accuracies.append(accuracy_score(labels[mask], preds[mask]))
        else:
            accuracies.append(np.nan)

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    ax1.plot(thresholds, accuracies, "b-", label="Accuracy")
    ax2.plot(thresholds, coverages, "r--", label="Coverage")

    ax1.set_xlabel("Confidence Threshold")
    ax1.set_ylabel("Accuracy", color="b")
    ax2.set_ylabel("Coverage (fraction of data)", color="r")
    ax1.set_title(title)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center left")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_training_curves(log_history, title="Training Curves", save_path=None):
    """Plot training loss and eval metrics from Trainer log_history."""
    train_steps, train_loss = [], []
    eval_steps, eval_loss, eval_f1 = [], [], []

    for entry in log_history:
        if "loss" in entry and "eval_loss" not in entry:
            train_steps.append(entry["step"])
            train_loss.append(entry["loss"])
        if "eval_loss" in entry:
            eval_steps.append(entry["step"])
            eval_loss.append(entry["eval_loss"])
            eval_f1.append(entry.get("eval_f1_macro", None))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(train_steps, train_loss, label="Train Loss", alpha=0.7)
    ax1.plot(eval_steps, eval_loss, "o-", label="Eval Loss")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"{title} — Loss")
    ax1.legend()

    if eval_f1 and eval_f1[0] is not None:
        ax2.plot(eval_steps, eval_f1, "s-", color="green", label="Eval F1 (macro)")
        ax2.set_xlabel("Step")
        ax2.set_ylabel("F1 Macro")
        ax2.set_title(f"{title} — F1 Macro")
        ax2.legend()
    else:
        ax2.set_visible(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
