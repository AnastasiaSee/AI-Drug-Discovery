import numpy as np
from sklearn.ensemble import RandomForestClassifier

def prediction_entropy(proba: np.ndarray) -> np.ndarray:
    """Энтропия предсказаний (чем выше — тем выше неопределённость)."""
    proba = np.clip(proba, 1e-10, 1-1e-10)
    entropy = -np.sum(proba * np.log2(proba), axis=1)
    return entropy


def least_confidence(proba: np.ndarray) -> np.ndarray:
    """Least Confidence sampling."""
    return 1 - np.max(proba, axis=1)


def margin_sampling(proba: np.ndarray) -> np.ndarray:
    """Margin Sampling (разница между лучшим и вторым)."""
    sorted_proba = np.sort(proba, axis=1)
    return sorted_proba[:, -1] - sorted_proba[:, -2]


def get_uncertainty_scores(model, X: np.ndarray, method: str = "entropy") -> np.ndarray:
    """
    Возвращает scores неопределённости для каждого примера.
    """
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
    else:
        proba = model["predict_proba"](X) if isinstance(model, dict) else None

    if method == "entropy":
        return prediction_entropy(proba)
    elif method == "least_confidence":
        return least_confidence(proba)
    elif method == "margin":
        return margin_sampling(proba)
    else:
        raise ValueError("Unknown uncertainty method")