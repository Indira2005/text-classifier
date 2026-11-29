"""Things every script shares: labels, data loading, metrics, MLflow setup."""
import argparse

import matplotlib

matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt
import mlflow
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             f1_score, precision_score, recall_score)

LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
SEED = 42


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", action="store_true",
                        help="use tiny fake data, only to check that the code runs")
    return parser.parse_args()


def load_data(sample=False):
    """Return {'train'|'validation'|'test': (texts, labels)}."""
    if sample:
        words = ["unhappy", "glad", "adoring", "furious", "scared", "shocked"]
        splits = {}
        for name, n in [("train", 20), ("validation", 5), ("test", 5)]:
            texts = [f"i feel {w} today {name} {i}" for w in words for i in range(n)]
            labels = [k for k in range(len(words)) for _ in range(n)]
            splits[name] = (texts, labels)
        return splits

    from datasets import load_dataset
    data = load_dataset("dair-ai/emotion", "split")
    return {name: (list(data[name]["text"]), list(data[name]["label"]))
            for name in ["train", "validation", "test"]}


def setup_mlflow(sample=False):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    name = "emotion-sample" if sample else "emotion"
    mlflow.set_experiment(name)
    return name


def get_metrics(y_true, y_pred, prefix):
    options = {"average": "macro", "zero_division": 0}
    return {
        f"{prefix}_macro_f1": f1_score(y_true, y_pred, **options),
        f"{prefix}_precision": precision_score(y_true, y_pred, **options),
        f"{prefix}_recall": recall_score(y_true, y_pred, **options),
    }


def log_report(y_true, y_pred, prefix):
    """Save the per-class report and confusion matrix into the current MLflow run."""
    ids = list(range(len(LABELS)))
    report = classification_report(y_true, y_pred, labels=ids,
                                   target_names=LABELS, zero_division=0)
    print(report)
    mlflow.log_text(report, f"{prefix}_report.txt")
    display = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=ids, display_labels=LABELS, xticks_rotation=45)
    display.figure_.tight_layout()
    mlflow.log_figure(display.figure_, f"{prefix}_confusion_matrix.png")
    plt.close(display.figure_)
