import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import Data, Dataset, InMemoryDataset
from tqdm import tqdm

logger = logging.getLogger(__name__)


# ====================== 1. SMILES → Molecule ======================
def smiles_to_molecule(smiles: str):
    """Конвертирует SMILES в RDKit molecule."""
    if pd.isna(smiles) or not isinstance(smiles, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol
    except:
        return None


# ====================== 2. Atom Features ======================
def get_atom_features(atom) -> np.ndarray:
    """Извлекает фичи атома (one-hot encoding)."""
    features = []
    
    # Atomic number (one-hot, up to 100)
    atomic_num = atom.GetAtomicNum()
    atomic_features = [1 if i == atomic_num else 0 for i in range(101)]
    features.extend(atomic_features)
    
    # Hybridization
    hybridization = [0] * 5
    hyb = atom.GetHybridization()
    hyb_types = [Chem.rdchem.HybridizationType.SP, 
                 Chem.rdchem.HybridizationType.SP2,
                 Chem.rdchem.HybridizationType.SP3,
                 Chem.rdchem.HybridizationType.SP3D,
                 Chem.rdchem.HybridizationType.SP3D2]
    try:
        idx = hyb_types.index(hyb)
        hybridization[idx] = 1
    except:
        pass
    features.extend(hybridization)
    
    # Other features
    features.append(1 if atom.GetIsAromatic() else 0)
    features.append(atom.GetDegree())
    features.append(atom.GetFormalCharge())
    
    return np.array(features, dtype=np.float32)


# ====================== 3. Edge Features ======================
def get_edge_features(bond) -> np.ndarray:
    """Извлекает фичи связи."""
    features = [0] * 4  # bond type: single, double, triple, aromatic
    
    bond_type = bond.GetBondType()
    if bond_type == Chem.rdchem.BondType.SINGLE:
        features[0] = 1
    elif bond_type == Chem.rdchem.BondType.DOUBLE:
        features[1] = 1
    elif bond_type == Chem.rdchem.BondType.TRIPLE:
        features[2] = 1
    elif bond_type == Chem.rdchem.BondType.AROMATIC:
        features[3] = 1
    
    features.append(1 if bond.GetIsConjugated() else 0)
    return np.array(features, dtype=np.float32)


# ====================== 4. Molecule → Graph ======================
def molecule_to_graph(mol) -> Data:
    """Конвертирует RDKit molecule в PyTorch Geometric Data."""
    if mol is None:
        return None

    # Atoms (nodes)
    atom_features = []
    for atom in mol.GetAtoms():
        atom_features.append(get_atom_features(atom))
    x = torch.tensor(atom_features, dtype=torch.float)

    # Bonds (edges)
    edge_index = []
    edge_attr = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        edge_index.append([i, j])
        edge_index.append([j, i])  # undirected
        features = get_edge_features(bond)
        edge_attr.append(features)
        edge_attr.append(features)

    if len(edge_index) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 5), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


# ====================== 5. Build Dataset ======================
def build_graph_dataset(df: pd.DataFrame, smiles_column: str = "smiles", target_column: str = "p_np") -> List[Data]:
    """Создаёт список графов из DataFrame."""
    logger.info("Building molecular graphs...")
    graphs = []
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Building graphs"):
        mol = smiles_to_molecule(row[smiles_column])
        if mol is None:
            continue
            
        graph = molecule_to_graph(mol)
        if graph is not None:
            graph.y = torch.tensor([row[target_column]], dtype=torch.long)
            graphs.append(graph)
    
    logger.info(f"Built {len(graphs)} molecular graphs.")
    return graphs


# ====================== 6-7. Save & Load ======================
def save_graph_dataset(graphs: List[Data], path: str = "data/processed/graphs.pt"):
    """Сохраняет графы."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(graphs, path)
    logger.info(f"Graphs saved to {path}")


def load_graph_dataset(path: str = "data/processed/graphs.pt") -> List[Data]:
    """Загружает графы."""
    graphs = torch.load(path, weights_only=False)
    logger.info(f"Loaded {len(graphs)} graphs from {path}")
    return graphs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    
    df = pd.read_csv("data/processed/BBBP_clean.csv")
    graphs = build_graph_dataset(df)
    save_graph_dataset(graphs)
    print("✅ Graph dataset created and saved!")