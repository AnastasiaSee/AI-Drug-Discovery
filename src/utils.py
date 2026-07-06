from pathlib import Path
import logging
import yaml

def setup_logging(level=logging.INFO):
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S"
    )

def load_config(config_path: str = "configs/config.yaml"):
    config_path = Path(config_path)
    if config_path.exists():
        with open(config_path) as f:
            return yaml.safe_load(f)
    return {}

def save_results(metrics: dict, path: str = "results/metrics.csv"):
    import pandas as pd
    pd.DataFrame([metrics]).to_csv(path, index=False)