import logging
from pathlib import Path
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score, precision_score,
    recall_score, accuracy_score, classification_report, confusion_matrix,
    roc_curve, precision_recall_curve, r2_score, mean_absolute_error, mean_squared_error
)

logger = logging.getLogger(__name__)

def evaluate_model(y_true, y_pred, y_proba=None, model_name: str = "model", task_type: str = "classification"):
    """
    Universal evaluation pipeline supporting both BBBP Classification 
    and Physics-Informed Regression tasks.
    """
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    if task_type == "classification":
        logger.info("=== Executing Classification Evaluation (BBBP Pipeline) ===")
        if y_proba is None:
            y_proba = y_pred

        metrics = {
            "roc_auc": roc_auc_score(y_true, y_proba),
            "pr_auc": average_precision_score(y_true, y_proba),
            "f1": f1_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "accuracy": accuracy_score(y_true, y_pred),
        }

        # Save tabular report
        pd.DataFrame([metrics]).to_csv(results_dir / f"{model_name}_metrics.csv", index=False)
        with open(results_dir / f"{model_name}_classification_report.txt", "w") as f:
            f.write(classification_report(y_true, y_pred, digits=4))

        for k, v in metrics.items():
            logger.info(f"{k.upper():<15}: {v:.4f}")

        # Plot 1: Confusion Matrix
        plt.figure(figsize=(5, 4))
        sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d', cmap='Blues')
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(results_dir / f"{model_name}_confusion_matrix.png")
        plt.close()

        # Plot 2: ROC & PR Curves side by side
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        ax1.plot(fpr, tpr, color='#00CC96', label=f'ROC-AUC = {metrics["roc_auc"]:.4f}')
        ax1.plot([0, 1], [0, 1], 'k--')
        ax1.set_title('ROC Curve')
        ax1.legend()

        prec, rec, _ = precision_recall_curve(y_true, y_proba)
        ax2.plot(rec, prec, color='#AB63FA', label=f'PR-AUC = {metrics["pr_auc"]:.4f}')
        ax2.set_title('Precision-Recall Curve (Critical for Drug Discovery)')
        ax2.legend()
        plt.savefig(results_dir / f"{model_name}_curves.png")
        plt.close()

    else:
        logger.info("=== Executing Physics Regression Evaluation (Remizov Physics Core) ===")
        
        # Continuous variable regression metrics
        metrics = {
            "r2": r2_score(y_true, y_pred),
            "mae": mean_absolute_error(y_true, y_pred),
            "rmse": np.sqrt(mean_squared_error(y_true, y_pred))
        }
        
        pd.DataFrame([metrics]).to_csv(results_dir / f"{model_name}_physics_metrics.csv", index=False)
        
        for k, v in metrics.items():
            logger.info(f"{k.upper():<15}: {v:.4f}")
            
        # Plot 1: True vs Predicted Values Plot
        plt.figure(figsize=(6, 5))
        plt.scatter(y_true, y_pred, alpha=0.6, color='#00BFFF')
        ideal_min, ideal_max = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
        plt.plot([ideal_min, ideal_max], [ideal_min, ideal_max], 'r--', label='Ideal Predictions')
        plt.title(f'Physics Constants Evaluation: True vs Pred ({model_name})')
        plt.xlabel('Ground Truth Physical Constant')
        plt.ylabel('GNN Predicted Constant')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(results_dir / f"{model_name}_regression_match.png")
        plt.close()

        # Plot 2: Error Residuals Distribution
        plt.figure(figsize=(6, 5))
        residuals = y_true - y_pred
        sns.histplot(residuals, kde=True, color='#FFA15A')
        plt.title('Physics Solver Residuals Distribution')
        plt.xlabel('Error Delta (True - Predicted)')
        plt.savefig(results_dir / f"{model_name}_residuals.png")
        plt.close()

    logger.info(f"All results for {model_name.upper()} saved directly to {results_dir}/")
    return metrics