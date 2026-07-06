import os
import pandas as pd
import torch
from torch_geometric.data import Data
from rdkit import Chem
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def atom_to_features(atom):
    """Превращает атом в вектор признаков (атомный номер)."""
    return [atom.GetAtomicNum()]

def bond_to_features(bond):
    """Превращает связь в числовой тип."""
    bond_type = bond.GetBondType()
    # Правильный путь в RDKit: Chem.rdchem.BondType
    if bond_type == Chem.rdchem.BondType.SINGLE: return [1.0]
    if bond_type == Chem.rdchem.BondType.DOUBLE: return [2.0]
    return [1.0]

def create_carbohydrate_graphs():
    """Читает CSV и создает граф-датасет с учетом температуры."""
    csv_path = PROJECT_ROOT / "data" / "raw" / "carbohydrates_kinetics.csv"
    output_path = PROJECT_ROOT / "data" / "processed" / "carbohydrates_graphs.pt"
    
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Сначала переместите собранный CSV в: {csv_path}")
        
    df = pd.read_csv(csv_path)
    graphs = []
    
    print(f"Преобразование {len(df)} кинетических точек в графы...")
    
    for _, row in df.iterrows():
        smiles = row['smiles']
        temperature = float(row['temperature_c'])
        target_k = float(row['rate_constant_min_1'])
        
        # Парсим молекулу через RDKit
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
            
        # Собираем признаки узлов (атомов)
        node_features = []
        for atom in mol.GetAtoms():
            node_features.append(atom_to_features(atom))
        x = torch.tensor(node_features, dtype=torch.float)
        
        # Добавляем температуру как глобальный признак к каждому атому
        # Модель GNN сразу будет знать, при какой температуре находится этот граф
        temp_tensor = torch.full((x.size(0), 1), temperature, dtype=torch.float)
        x = torch.cat([x, temp_tensor], dim=-1)
        
        # Собираем связи (ребра графа)
        edge_indices = []
        edge_attrs = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            edge_indices.append([i, j])
            edge_indices.append([j, i])  # Граф ненаправленный
            
            features = bond_to_features(bond)
            edge_attrs.append(features)
            edge_attrs.append(features)
            
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        
        # Целевая переменная — константа скорости k
        y = torch.tensor([target_k], dtype=torch.float)
        
        # Собираем объект PyG Data
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
        graphs.append(data)
        
    # Создаем папку processed, если её нет, и сохраняем
    os.makedirs("data/processed", exist_ok=True)
    torch.save(graphs, output_path)
    print(f"[+] Графы успешно сохранены в: {output_path}")

if __name__ == "__main__":
    create_carbohydrate_graphs()