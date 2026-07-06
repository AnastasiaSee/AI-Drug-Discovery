# AI Drug Discovery Pipeline

**End-to-end ML pipeline** для предсказания молекулярных свойств (Blood-Brain Barrier Penetration).

## Структура проекта
AI-Drug-Discovery/
├── data/                  # сырые и обработанные данные
├── models/                # сохранённые модели
├── results/               # метрики, графики, отчёты
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── fingerprints.py
│   ├── graph.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   ├── hpo.py
│   ├── active_learning.py
│   ├── uncertainty.py
│   └── utils.py
├── configs/
├── notebooks/
└── README.md
text## Основные возможности
- Генерация Morgan Fingerprints + RDKit descriptors
- Graph Neural Networks (GCN, GIN, GAT)
- Strong Random Forest baseline
- Active Learning + Uncertainty Sampling
- Hyperparameter Optimization с Optuna + визуализацией
- Полноценная оценка (ROC-AUC, PR-AUC, Confusion Matrix, PR/ROC curves)

## Как запустить

```bash
# 1. Установка зависимостей
pip install -r requirements.txt

# 2. Предобработка данных
python src/preprocessing.py

# 3. Генерация fingerprints
python src/fingerprints.py

# 4. Обучение Random Forest
python src/train.py

# 5. Hyperparameter Tuning
python src/hpo.py
Лучшие результаты (пример)

ROC-AUC: 0.93+
PR-AUC: 0.97+
F1-score: ~0.93

Дальнейшее развитие

Mol2Vec / Graphormer
Интерпретация предсказаний (SHAP, Attention)
Деплой модели (Streamlit / FastAPI)
