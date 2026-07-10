import torch
import torch.nn.functional as F

from torch import nn
from torch_geometric.nn import (
    NNConv,
    global_mean_pool,
)
from sklearn.ensemble import RandomForestClassifier

# ====================== GNN Models with 3D Edge Features Support ======================

class GCNModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        # Internal neural networks to process 3D spatial edge distances (dimension = 1)
        edge_nn1 = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim * hidden_dim))
        edge_nn2 = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim * hidden_dim))
        edge_nn3 = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim * hidden_dim))
        
        # NNConv layers absorb both node states and 3D spatial edge metrics
        self.conv1 = NNConv(input_dim, hidden_dim, edge_nn1, aggr='mean')
        self.conv2 = NNConv(hidden_dim, hidden_dim, edge_nn2, aggr='mean')
        self.conv3 = NNConv(hidden_dim, hidden_dim, edge_nn3, aggr='mean')
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def forward(self, data):
        # Forward pass tracking spatial inter-atomic distances via edge_attr
        x = F.relu(self.conv1(data.x, data.edge_index, data.edge_attr))
        x = F.relu(self.conv2(x, data.edge_index, data.edge_attr))
        x = F.relu(self.conv3(x, data.edge_index, data.edge_attr))
        x = global_mean_pool(x, data.batch)
        x = self.dropout(x)
        return self.classifier(x).view(-1)


class GINModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        edge_nn1 = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim * hidden_dim))
        edge_nn2 = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim * hidden_dim))
        edge_nn3 = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim * hidden_dim))
        
        self.conv1 = NNConv(input_dim, hidden_dim, edge_nn1, aggr='mean')
        self.conv2 = NNConv(hidden_dim, hidden_dim, edge_nn2, aggr='mean')
        self.conv3 = NNConv(hidden_dim, hidden_dim, edge_nn3, aggr='mean')
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def forward(self, data):
        x = F.relu(self.conv1(data.x, data.edge_index, data.edge_attr))
        x = F.relu(self.conv2(x, data.edge_index, data.edge_attr))
        x = F.relu(self.conv3(x, data.edge_index, data.edge_attr))
        x = global_mean_pool(x, data.batch)
        x = self.dropout(x)
        return self.classifier(x).view(-1)


class GATModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, heads: int = 4, dropout: float = 0.2):
        super().__init__()
        edge_nn1 = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, input_dim * hidden_dim))
        edge_nn2 = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim * hidden_dim))
        edge_nn3 = nn.Sequential(nn.Linear(1, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim * hidden_dim))
        
        self.conv1 = NNConv(input_dim, hidden_dim, edge_nn1, aggr='mean')
        self.conv2 = NNConv(hidden_dim, hidden_dim, edge_nn2, aggr='mean')
        self.conv3 = NNConv(hidden_dim, hidden_dim, edge_nn3, aggr='mean')
        
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1)
        )

    def forward(self, data):
        x = F.relu(self.conv1(data.x, data.edge_index, data.edge_attr))
        x = F.relu(self.conv2(x, data.edge_index, data.edge_attr))
        x = F.relu(self.conv3(x, data.edge_index, data.edge_attr))
        x = global_mean_pool(x, data.batch)
        x = self.dropout(x)
        return self.classifier(x).view(-1)


# ====================== Random Forest (Functional Interface) ======================

def create_rf_model(n_estimators: int = 500, max_depth: int = 12, random_state: int = 42, **kwargs):
    """Creates and configurations a Random Forest classifier instance."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
        **kwargs
    )

def train_rf_model(model, X_train, y_train):
    """Executes structural optimization loop for RandomForest targets."""
    model.fit(X_train, y_train)
    return model

def predict_rf(model, X):
    """Generates discrete class array mapping decisions."""
    return model.predict(X)

def predict_proba_rf(model, X):
    """Computes categorical validation metrics matrix coefficients."""
    return model.predict_proba(X)


# ====================== Model Factory Interface ======================

def get_model(model_name: str, input_dim: int = None, hidden_dim: int = 128, dropout: float = 0.2, **kwargs):
    """
    Acts as a centralized system controller assigning deep network architectures.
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

    if model_name == "gcn":
        return GCNModel(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout)
    if model_name == "gin":
        return GINModel(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout)
    if model_name == "gat":
        return GATModel(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout)

    raise ValueError(f"Unknown model architecture descriptor: {model_name}")


if __name__ == "__main__":
    print("Models module loaded (functional style).")
    print("Available layers updated with complete 3D spatial properties matrix support.")