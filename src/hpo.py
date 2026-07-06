import logging
import optuna
import matplotlib.pyplot as plt
import pandas as pd
import torch
from pathlib import Path
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from models import get_model
from data_loader import data_loader
from graph import load_graph_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def objective_rf(trial):
    """Hyperparameter tuning для Random Forest."""
    n_estimators = trial.suggest_int("n_estimators", 200, 800, step=100)
    max_depth = trial.suggest_int("max_depth", 10, 25)
    min_samples_split = trial.suggest_int("min_samples_split", 2, 10)

    X, y = load_features()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model_obj = get_model("rf", n_estimators=n_estimators, max_depth=max_depth, 
                         min_samples_split=min_samples_split)
    model_obj["train"](X_train, y_train)
    y_proba = model_obj["predict_proba"](X_test)[:, 1]

    return roc_auc_score(y_test, y_proba)


def objective_gnn(trial):
    """Hyperparameter tuning для GNN (GCN, GIN, GAT)."""
    model_name = trial.suggest_categorical("model_name", ["gcn", "gin", "gat"])
    hidden_dim = trial.suggest_int("hidden_dim", 64, 256, step=32)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)

    graphs = load_graph_dataset("data/processed/graphs.pt")
    train_g, val_g = train_test_split(graphs, test_size=0.25, random_state=42)
    
    train_loader = DataLoader(train_g, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_g, batch_size=128)

    model = get_model(model_name, input_dim=graphs[0].x.shape[1],
                     hidden_dim=hidden_dim, dropout=dropout)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.BCEWithLogitsLoss()

    for epoch in range(25):  # ускоренный тюнинг
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(batch)
            loss = criterion(out, batch.y.float())
            loss.backward()
            optimizer.step()

    # Validation
    model.eval()
    y_true, y_proba = [], []
    with torch.no_grad():
        for batch in val_loader:
            out = model(batch)
            prob = torch.sigmoid(out)
            y_proba.extend(prob.cpu().numpy())
            y_true.extend(batch.y.cpu().numpy())

    score = roc_auc_score(y_true, y_proba)
    return score


def run_hpo(model_type: str = "rf", n_trials: int = 25, study_name: str = "bbbp_hpo"):
    """Запуск Hyperparameter Optimization."""
    logger.info(f"Starting Optuna HPO → {model_type.upper()} | Trials: {n_trials}")

    study = optuna.create_study(direction="maximize", study_name=study_name)
    
    if model_type.lower() == "rf":
        study.optimize(objective_rf, n_trials=n_trials)
    else:
        study.optimize(objective_gnn, n_trials=n_trials)

    # Результаты
    logger.info(f"Best ROC-AUC: {study.best_value:.4f}")
    logger.info(f"Best params: {study.best_params}")

    # Сохранение
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    
    history = pd.DataFrame([t.params for t in study.trials])
    history["value"] = [t.value for t in study.trials]
    history.to_csv(results_dir / f"hpo_{model_type}_history.csv", index=False)

    # Визуализация
    try:
        optuna.visualization.matplotlib.plot_optimization_history(study)
        plt.savefig(results_dir / f"hpo_{model_type}_history.png")
        plt.close()

        optuna.visualization.matplotlib.plot_param_importances(study)
        plt.savefig(results_dir / f"hpo_{model_type}_importance.png")
        plt.close()
    except:
        logger.warning("Visualization failed (matplotlib issue)")

    logger.info(f"✅ HPO completed. Results saved in results/")
    return study


def load_features():
    df = pd.read_csv("data/processed/BBBP_fingerprints.csv")
    fp_cols = [col for col in df.columns if col.startswith("FP_")]
    return df[fp_cols].values, df["p_np"].values


if __name__ == "__main__":
    print("Available HPO modes: rf, gcn, gin, gat")
    # study = run_hpo("rf", n_trials=20)
    # study = run_hpo("gcn", n_trials=15)
    # study = run_hpo("gin", n_trials=12)