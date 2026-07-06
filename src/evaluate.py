import logging
from pathlib import Path
import joblib
import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, precision_score,
    recall_score, accuracy_score, classification_report, confusion_matrix,
    roc_curve, precision_recall_curve
)

from models import get_model
from graph import load_graph_dataset

logger = logging.getLogger(__name__)


def load_model(model_name: str, model_type: str = "rf"):
    """Загружает сохранённую модель."""
    models_dir = Path("models")
    
    if model_type.lower() in ["rf", "randomforest"]:
        path = models_dir / f"{model_name}_rf.joblib"
        model = joblib.load(path)
        return model, "rf"
    else:
        # Для GNN нужно сначала создать модель, потом загрузить weights
        path = models_dir / f"{model_name}_gnn.pth"
        # Пример: нужно знать input_dim
        logger.warning("GNN loading requires model creation first. Not fully implemented yet.")
        return None, "gnn"


def evaluate_model(y_true, y_pred, y_proba, model_name: str = "model"):
    """Полная оценка модели для Drug Discovery."""
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    # Основные метрики
    metrics = {
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "average_precision": average_precision_score(y_true, y_proba),
        "f1": f1_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }

    # Сохранение метрик
    pd.DataFrame([metrics]).to_csv(results_dir / "metrics.csv", index=False)

    with open(results_dir / "classification_report.txt", "w") as f:
        f.write(classification_report(y_true, y_pred, digits=4))

    logger.info("=== Classification Metrics ===")
    for k, v in metrics.items():
        logger.info(f"{k.upper():<15}: {v:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(results_dir / "confusion_matrix.png")
    plt.close()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC-AUC = {metrics["roc_auc"]:.4f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.savefig(results_dir / "roc_curve.png")
    plt.close()

    # Precision-Recall Curve (самая важная в Drug Discovery)
    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    plt.figure(figsize=(8, 6))
    plt.plot(rec, prec, label=f'PR-AUC = {metrics["pr_auc"]:.4f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve (Critical for Drug Discovery)')
    plt.legend()
    plt.savefig(results_dir / "pr_curve.png")
    plt.close()

    logger.info(f"✅ All evaluation results saved to {results_dir}/")
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    print("Evaluation module ready. Use from train.py or directly.")