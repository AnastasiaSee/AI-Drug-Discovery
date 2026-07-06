from pathlib import Path
import pandas as pd
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

class DataLoader:
    """
    Универсальный загрузчик молекулярных датасетов.
    """

    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def load_csv(self, filename: str) -> pd.DataFrame:
        """Загружает CSV файл."""
        path = self.data_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        df = pd.read_csv(path)
        logger.info(f"Loaded {filename} → shape: {df.shape}")
        return df

    def load_processed(self, filename: str = "BBBP_clean.csv") -> pd.DataFrame:
        """Загружает обработанные данные."""
        path = Path("data/processed") / filename
        if not path.exists():
            raise FileNotFoundError(f"Processed file not found: {path}")
        return pd.read_csv(path)

    def get_available_datasets(self) -> list:
        """Список доступных датасетов."""
        return [f.name for f in self.data_dir.glob("*.csv")]

    def info(self, data: pd.DataFrame):
        """Подробная информация о датасете."""
        print("=" * 60)
        print("DATASET INFO")
        print("=" * 60)
        print(f"Shape: {data.shape}")
        print(f"Columns: {list(data.columns)}")
        print(f"Target distribution:\n{data['p_np'].value_counts() if 'p_np' in data.columns else 'No target'}")
        print("=" * 60)
        print(data.head(3))
        print("=" * 60)


# Singleton для удобства
data_loader = DataLoader()