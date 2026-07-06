import os
import pandas as pd
import torch
from torch_geometric.data import Data
from rdkit import Chem
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

def atom_to_features(atom):
    return [atom.GetAtomicNum()]

def bond_to_features(bond):
    bond_type = bond.GetBondType()
    if bond_type == Chem.rdchem.BondType.SINGLE: return [1.0]
    if bond_type == Chem.rdchem.BondType.DOUBLE: return [2.0]
    return [1.0]

def process_file(filename, output_name):
    csv_path = f"data/raw/{filename}"
    output_path = f"data/processed/{output_name}"
    
    if not os.path.exists(csv_path):
        logger.error(f"Файл не найден в data/raw/: {filename}. Запустите сначала download_tdc_data.py")
        return

    df = pd.read_csv(csv_path)
    graphs = []
    
    logger.info(f"Конвертация {filename} в графы PyG...")
    for _, row in df.iterrows():
        smiles = row['smiles']
        target = float(row['target_value'])
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: continue
        
        node_features = []
        for atom in mol.GetAtoms():
            node_features.append(atom_to_features(atom))
        x = torch.tensor(node_features, dtype=torch.float)
        
        # Добавляем фиктивный второй признак (1.0) для сохранения input_dim=2,
        # чтобы архитектура gcn в train_physics.py не падала
        dummy_feature = torch.ones((x.size(0), 1), dtype=torch.float)
        x = torch.cat([x, dummy_feature], dim=-1)
        
        edge_indices = []
        edge_attrs = []
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            edge_indices.extend([[i, j], [j, i]])
            feat = bond_to_features(bond)
            edge_attrs.extend([feat, feat])
            
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        y = torch.tensor([target], dtype=torch.float)
        
        graphs.append(Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y))
        
    os.makedirs("data/processed", exist_ok=True)
    torch.save(graphs, output_path)
    logger.info(f"[+] Сохранено: {output_path} ({len(graphs)} графов)")

if __name__ == "__main__":
    process_file("metabolic_stability.csv", "metabolic_graphs.pt")
    process_file("permeability_pampa.csv", "permeability_graphs.pt")