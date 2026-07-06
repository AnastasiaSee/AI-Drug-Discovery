import logging
import numpy as np
from sklearn.model_selection import train_test_split

from data_loader import data_loader
from uncertainty import get_uncertainty_scores

logger = logging.getLogger(__name__)


def active_learning_loop(
    model,
    X_pool,
    y_pool,
    X_test,
    y_test,
    n_iterations: int = 5,
    n_samples_per_iter: int = 50,
    uncertainty_method: str = "entropy"
):
    """
    Простая реализация Active Learning.
    """
    logger.info("Starting Active Learning...")

    results = []

    for iteration in range(n_iterations):
        # Получаем uncertainty scores
        uncertainty = get_uncertainty_scores(model, X_pool, method=uncertainty_method)
        
        # Выбираем самые неопределённые примеры
        uncertain_indices = np.argsort(uncertainty)[-n_samples_per_iter:]
        
        # Добавляем в обучение
        X_new = X_pool[uncertain_indices]
        y_new = y_pool[uncertain_indices]
        
        # Обучаем заново (для RF)
        if hasattr(model, "fit"):
            model.fit(np.vstack([X_pool, X_new]), np.hstack([y_pool, y_new]))
        else:
            # Для словаря RF
            model["train"](np.vstack([X_pool, X_new]), np.hstack([y_pool, y_new]))

        # Удаляем использованные примеры из пула
        mask = np.ones(len(X_pool), bool)
        mask[uncertain_indices] = False
        X_pool = X_pool[mask]
        y_pool = y_pool[mask]

        # Оценка
        y_pred = model.predict(X_test) if hasattr(model, "predict") else model["predict"](X_test)
        acc = (y_pred == y_test).mean()
        
        logger.info(f"Iteration {iteration+1}/{n_iterations} | Accuracy: {acc:.4f} | Labeled: {n_samples_per_iter}")
        results.append(acc)

    return results


if __name__ == "__main__":
    print("Active Learning module ready.")