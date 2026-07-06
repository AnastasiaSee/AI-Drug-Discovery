import os
import pandas as pd
import logging
from tdc.single_pred import ADME

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

def download_tdc():
    raw_dir = os.path.abspath("data/raw")
    os.makedirs(raw_dir, exist_ok=True)
    
    logger.info("Загрузка датасета HLM (Metabolic Stability) через TDC SDK...")
    try:
        data_metabolic = ADME(name='Subcellular_Fraction_Clearance_HLM')
        df_metabolic = data_metabolic.get_data()
        df_metabolic = df_metabolic.rename(columns={'Drug': 'smiles', 'Y': 'target_value'})
        df_metabolic.to_csv(os.path.join(raw_dir, "metabolic_stability.csv"), index=False)
        logger.info(f"[+] Успешно сохранено: metabolic_stability.csv (Строк: {len(df_metabolic)})")
    except Exception as e:
        logger.error(f"[-] Ошибка загрузки метаболизма: {e}")

    logger.info("Загрузка датасета PAMPA (Permeability) через TDC SDK...")
    try:
        data_pampa = ADME(name='PAMPA_NCATS')
        df_pampa = data_pampa.get_data()
        df_pampa = df_pampa.rename(columns={'Drug': 'smiles', 'Y': 'target_value'})
        df_pampa.to_csv(os.path.join(raw_dir, "permeability_pampa.csv"), index=False)
        logger.info(f"[+] Успешно сохранено: permeability_pampa.csv (Строк: {len(df_pampa)})")
    except Exception as e:
        logger.error(f"[-] Ошибка загрузки проницаемости: {e}")

if __name__ == "__main__":
    download_tdc()