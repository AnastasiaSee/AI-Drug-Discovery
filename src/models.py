import torch
import torch.nn.functional as F

from torch import nn
from torch_geometric.nn import (
    GCNConv,
    GINConv,
    GATConv,
    global_mean_pool,
)
from sklearn.ensemble import RandomForestClassifier


# ====================== GNN Models (минимальные классы - необходимы для PyTorch) ======================

class GCNModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.conv3 = GCNConv(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def forward(self, data):
        x = F.relu(self.conv1(data.x, data.edge_index))
        x = F.relu(self.conv2(x, data.edge_index))
        x = F.relu(self.conv3(x, data.edge_index))
        x = global_mean_pool(x, data.batch)
        x = self.dropout(x)
        return self.classifier(x).view(-1)


class GINModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.conv1 = GINConv(nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)))
        self.conv2 = GINConv(nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)))
        self.conv3 = GINConv(nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def forward(self, data):
        x = F.relu(self.conv1(data.x, data.edge_index))
        x = F.relu(self.conv2(x, data.edge_index))
        x = F.relu(self.conv3(x, data.edge_index))
        x = global_mean_pool(x, data.batch)
        x = self.dropout(x)
        return self.classifier(x).view(-1)


class GATModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.conv1 = GATConv(input_dim, hidden_dim, heads=heads, dropout=dropout)
        self.conv2 = GATConv(hidden_dim * heads, hidden_dim, heads=heads, dropout=dropout)
        self.conv3 = GATConv(hidden_dim * heads, hidden_dim, heads=1, concat=False, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def forward(self, data):
        x = F.elu(self.conv1(data.x, data.edge_index))
        x = F.elu(self.conv2(x, data.edge_index))
        x = F.elu(self.conv3(x, data.edge_index))
        x = global_mean_pool(x, data.batch)
        x = self.dropout(x)
        return self.classifier(x).view(-1)


# ====================== Random Forest (через функции) ======================

def create_rf_model(n_estimators: int = 500, max_depth: int = 12, random_state: int = 42, **kwargs):
    """Создаёт и возвращает Random Forest модель."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
        **kwargs
    )


def train_rf_model(model, X_train, y_train):
    """Обучает Random Forest."""
    model.fit(X_train, y_train)
    return model


def predict_rf(model, X):
    """Предсказание классов."""
    return model.predict(X)


def predict_proba_rf(model, X):
    """Предсказание вероятностей."""
    return model.predict_proba(X)


# ====================== Model Factory (функциональный стиль) ======================

def get_model(model_name: str, input_dim: int = None, hidden_dim: int = 128, dropout: float = 0.2, **kwargs):
    """
    Возвращает модель или словарь функций для Random Forest.
    """
    model_name = model_name.lower().strip()

    if model_name in ["randomforest", "rf"]:
        model = create_rf_model(**kwargs)
        return {
            "model": model,
            "train": lambda X, y: train_rf_model(model, X, y),
            "predict": lambda X: predict_rf(model, X),
            "predict_proba": lambda X: predict_proba_rf(model, X),
            "name": "RandomForest"
        }

    # GNN модели
    if model_name == "gcn":
        return GCNModel(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout)
    if model_name == "gin":
        return GINModel(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout)
    if model_name == "gat":
        return GATModel(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout, **kwargs)

    raise ValueError(f"Unknown model: {model_name}. Available: gcn, gin, gat, rf/randomforest")


if __name__ == "__main__":
    print("Models module loaded (functional style).")
    print("Available: GCN, GIN, GAT, RandomForest (rf)")

    # Тест
    rf = get_model("rf")
    print(f"Created: {rf['name']}")