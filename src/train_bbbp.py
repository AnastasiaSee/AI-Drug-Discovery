import logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import joblib
from torch_geometric.loader import DataLoader

from sklearn.model_selection import train_test_split

from models import get_model
from data_loader import data_loader
from graph import build_graph_dataset, load_graph_dataset
from evaluate import evaluate_model
from hpo import run_hpo

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_features(target_column: str = "p_np"):
    """Загрузка fingerprints для RF."""
    df = pd.read_csv("data/processed/BBBP_fingerprints.csv")
    fp_cols = [col for col in df.columns if col.startswith("FP_")]
    X = df[fp_cols].values
    y = df[target_column].values
    return X, y


def save_model(model, model_name: str, model_type: str = "rf"):
    """Сохранение модели."""
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    if model_type.lower() in ["rf", "randomforest"]:
        path = models_dir / f"{model_name}_rf.joblib"
        joblib.dump(model, path)
    else:
        path = models_dir / f"{model_name}_gnn.pth"
        torch.save(model.state_dict(), path)
    logger.info(f"Model saved → {path}")


def train_model(
    model_name: str = "rf",
    use_hpo: bool = False,
    n_trials: int = 20,
    epochs: int = 40,
    save_name: str = None,
    **kwargs
):
    logger.info(f"🚀 Training {model_name.upper()} | HPO: {use_hpo}")

    if model_name.lower() in ["rf", "randomforest"]:
        X, y = load_features()
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )

        if use_hpo:
            study = run_hpo("rf", n_trials=n_trials)
            best_params = study.best_params
            model_obj = get_model("rf", **best_params)
        else:
            model_obj = get_model(model_name, **kwargs)

        model = model_obj["model"] if isinstance(model_obj, dict) else model_obj
        model_obj["train"](X_train, y_train)

        y_pred = model_obj["predict"](X_test)
        y_proba = model_obj["predict_proba"](X_test)[:, 1]

    else:
        # ==================== GNN Training (GCN, GIN, GAT) ====================
        logger.info(f"Training GNN model: {model_name.upper()}")
        
        if use_hpo:
            study = run_hpo(model_name, n_trials=n_trials)
            best_params = study.best_params
            model = get_model(model_name, **best_params)
        else:
            model = get_model(model_name, **kwargs)

        graphs = load_graph_dataset("data/processed/graphs.pt")
        train_g, test_g = train_test_split(graphs, test_size=0.25, random_state=42)
        
        train_loader = DataLoader(train_g, batch_size=64, shuffle=True)
        test_loader = DataLoader(test_g, batch_size=128)

        optimizer = torch.optim.Adam(model.parameters(), lr=kwargs.get("lr", 0.01))
        criterion = torch.nn.BCEWithLogitsLoss()

        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for batch in train_loader:
                optimizer.zero_grad()
                out = model(batch)
                loss = criterion(out, batch.y.float())
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_loader):.4f}")

        # Evaluation
        model.eval()
        y_true, y_pred, y_proba = [], [], []
        with torch.no_grad():
            for batch in test_loader:
                out = model(batch)
                prob = torch.sigmoid(out)
                y_proba.extend(prob.cpu().numpy())
                y_pred.extend((prob > 0.5).cpu().numpy().astype(int))
                y_true.extend(batch.y.cpu().numpy())

    # Полная оценка + сохранение графиков
    metrics = evaluate_model(
        y_test if 'y_test' in locals() else y_true, 
        y_pred, 
        y_proba, 
        model_name=save_name or model_name
    )

    # Сохранение модели
    final_name = save_name or f"best_{model_name}"
    save_model(model if 'model' in locals() else model_obj["model"] if 'model_obj' in locals() else model, 
               final_name, model_name)

    logger.info("🎉 Training completed successfully!")
    return model if 'model' in locals() else model_obj, metrics


if __name__ == "__main__":
    # === Рекомендуемые сценарии ===

    # 1. Random Forest (быстро)
    model, metrics = train_model("rf", save_name="rf_final")

    # 2. Random Forest + HPO
    # model, metrics = train_model("rf", use_hpo=True, n_trials=25, save_name="rf_hpo")

    # 3. GNN модели
    # model, metrics = train_model("gcn", epochs=50, save_name="gcn_final")
    # model, metrics = train_model("gin", epochs=50, save_name="gin_final")
    # model, metrics = train_model("gat", epochs=40, save_name="gat_final")

    print(f"\nFinal ROC-AUC: {metrics.get('roc_auc', 'N/A'):.4f}")