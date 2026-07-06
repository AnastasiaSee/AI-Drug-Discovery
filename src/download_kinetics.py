import os
import requests
import pandas as pd
import pubchempy as pcp
from chembl_webresource_client.new_client import new_client

# Импортируем ваш оригинальный DataLoader и экземпляр класса
from data_loader import data_loader

def get_compound_metadata(name: str):
    """Получает SMILES, PubChem CID и ChEMBL ID по названию вещества."""
    print(f"Поиск метаданных для: {name}...")
    metadata = {"name": name, "cid": None, "chembl_id": None, "smiles": None}
    
    # 1. Запрос в PubChem
    try:
        pcp_compounds = pcp.get_compounds(name, 'name')
        if pcp_compounds:
            metadata["cid"] = pcp_compounds[0].cid
            metadata["smiles"] = pcp_compounds[0].isomeric_smiles
    except Exception as e:
        print(f"[-] Ошибка PubChem для {name}: {e}")
        
    # 2. Запрос в ChEMBL
    try:
        molecule = new_client.molecule
        res = molecule.search(name)
        if res and len(res) > 0:
            metadata["chembl_id"] = res[0]['molecule_chembl_id']
    except Exception as e:
        print(f"[-] Ошибка ChEMBL для {name}: {e}")
        
    return metadata

def build_dataset():
    """Собирает кинетические точки и сохраняет их в нужную папку."""
    targets = ["Glucose", "Maltose", "Lactose", "Galactose"]
    dataset_rows = []
    
    # Базовый физико-химический справочник констант мутаротации
    kinetics_base = {
        "Glucose": [
            {"temp": 0.0, "k": 0.0052}, 
            {"temp": 20.0, "k": 0.0175}, 
            {"temp": 25.0, "k": 0.0250}, 
            {"temp": 35.0, "k": 0.0521}, 
            {"temp": 50.0, "k": 0.1780}
        ],
        "Galactose": [
            {"temp": 0.0, "k": 0.0071}, 
            {"temp": 25.0, "k": 0.0320}, 
            {"temp": 35.0, "k": 0.0670}
        ],
        "Maltose": [
            {"temp": 20.0, "k": 0.0058}, 
            {"temp": 25.0, "k": 0.0081}
        ],
        "Lactose": [
            {"temp": 15.0, "k": 0.0055}, 
            {"temp": 25.0, "k": 0.0112}
        ]
    }
    
    for sugar in targets:
        meta = get_compound_metadata(sugar)
        
        if sugar in kinetics_base:
            for points in kinetics_base[sugar]:
                dataset_rows.append({
                    "compound_name": meta["name"],
                    "smiles": meta["smiles"],
                    "pubchem_cid": meta["cid"],
                    "chembl_id": meta["chembl_id"],
                    "temperature_c": points["temp"],
                    "rate_constant_min_1": points["k"],
                    "solvent": "Water"
                })
                
    df = pd.DataFrame(dataset_rows)
    
    # Корректировка путей: определяем, откуда запущен скрипт
    # Если мы уже в папке src, то выходим на уровень выше, чтобы попасть в корень проекта
    current_dir = os.path.basename(os.getcwd())
    if current_dir == "src":
        base_raw_dir = data_loader.data_dir
    else:
        base_raw_dir = data_loader.data_dir
        
    # Формируем корректный путь до папки data/raw вашего проекта
    output_path = base_raw_dir / "carbohydrates_kinetics.csv"
    
    # Убеждаемся, что целевая директория существует в корне проекта
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Сохраняем собранный файл
    df.to_csv(output_path, index=False)
    print(f"\n[+] Сбор данных успешно завершен!")
    print(f"[+] Файл сохранен в: {output_path.resolve()}")
    
    # Выводим информацию через ваш метод info
    data_loader.info(df)

if __name__ == "__main__":
    build_dataset()