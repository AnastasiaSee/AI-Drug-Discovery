import logging
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split

from models import get_model
from graph import load_graph_dataset
from kinetics_solver import RemezovPhysicsSolver

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

def train_physics_model(task_type: str = "mutarotation", epochs: int = 200):
    logger.info(f"Запуск физического ИИ-пайплайна. Задача: {task_type.upper()}")
    
    # Решатель уравнений Ремизова
    solver = RemezovPhysicsSolver(n_steps=20)
    
    # Конфигурация под разные задачи
    if task_type == "mutarotation":
        graphs_path = "data/processed/carbohydrates_graphs.pt"
        out_features = 3  # Модель предсказывает коэффициенты a, b, c
        criterion = torch.nn.MSELoss()
    elif task_type == "metabolic":
        graphs_path = "data/processed/metabolic_graphs.pt"
        out_features = 2  # Предсказываем Vmax и Km для Михаэлиса-Ментен
        criterion = torch.nn.MSELoss()
    elif task_type == "permeability":
        graphs_path = "data/processed/permeability_graphs.pt"
        out_features = 2  # Предсказываем D и K для уравнений Фика
        criterion = torch.nn.MSELoss()
        
    # Загрузка графов
    graphs = load_graph_dataset(graphs_path)
    train_g, test_g = train_test_split(graphs, test_size=0.25, random_state=42)
    
    train_loader = DataLoader(train_g, batch_size=4, shuffle=True)
    test_loader = DataLoader(test_g, batch_size=4)
    
    # Инициализируем базовую GCN, принудительно переписав размерности
    model = get_model("gcn", input_dim=2, hidden_dim=64)
    
    # Динамически перестраиваем финальный слой под количество коэффициентов
    if hasattr(model, 'lin'):
        model.lin = torch.nn.Linear(model.lin.in_channels, out_features)
    elif hasattr(model, 'classifier'):
        if isinstance(model.classifier, torch.nn.Sequential):
            in_features = model.classifier[0].in_features
            model.classifier = torch.nn.Linear(in_features, out_features)
        else:
            model.classifier = torch.nn.Linear(model.classifier.in_features, out_features)
        
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    # Добавляем планировщик скорости обучения
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=15, factor=0.5)

    # --- НАЧАЛО ЦИКЛА ОБУЧЕНИЯ ---
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(batch)
            
            if out.dim() == 1:
                current_batch_size = batch.num_graphs if hasattr(batch, 'num_graphs') else len(batch.y)
                out = out.view(current_batch_size, out_features)
            
            if task_type == "mutarotation":
                out_bounded = torch.nn.functional.softplus(out)
                a, b, c = out_bounded[:, 0], out_bounded[:, 1], out_bounded[:, 2]
                
                y_init = torch.ones_like(a)
                y_calculated = solver.solve_mutarotation(y_init, a, b, c, dt=1.0)
                
                data_loss = criterion(a, batch.y.float())
                physics_penalty = criterion(y_calculated, torch.full_like(y_calculated, 0.77))
                
                loss = data_loss + 0.1 * physics_penalty
            
            elif task_type == "metabolic":
                out_bounded = torch.nn.functional.softplus(out) * 0.1
                Vmax, Km = out_bounded[:, 0], out_bounded[:, 1]
                c_init = torch.ones_like(Vmax)
                c_calculated = solver.solve_metabolic_stability(c_init, Vmax, Km, dt=1.0)
                
                loss = criterion(Vmax, batch.y.float()) + 0.1 * criterion(c_calculated, batch.y.float())
                
            elif task_type == "permeability":
                out_bounded = torch.nn.functional.softplus(out) * 0.01
                D, K = out_bounded[:, 0], out_bounded[:, 1]
                u_init = torch.zeros_like(D)
                u_calculated = solver.solve_membrane_diffusion(u_init, D, K, dt=1.0)
                
                loss = criterion(D, batch.y.float()) + 0.1 * criterion(u_calculated, batch.y.float())
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
   
        # Шаг планировщика в конце каждой эпохи
        epoch_loss = total_loss / len(train_loader)
        scheduler.step(epoch_loss)
        
        # Вывод лога с текущим значением LR
        if (epoch + 1) % 10 == 0:
            logger.info(f"Эпоха {epoch+1}/{epochs} | Физический Loss: {epoch_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.5f}")

    logger.info(f"Обучение для задачи {task_type.upper()} успешно завершено!")

#if __name__ == "__main__":
#    train_physics_model(task_type="mutarotation", epochs=200)

#if __name__ == "__main__":
    # Переключаем на метаболическую стабильность (Михаэлис-Ментен + Ремизов)
#    train_physics_model(task_type="metabolic", epochs=200)

if __name__ == "__main__":
    # Запускаем предсказание проницаемости клеточных мембран (Диффузия Фика + Ремизов)
    train_physics_model(task_type="permeability", epochs=200)