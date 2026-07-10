import os
import pandas as pd
import torch
import numpy as np
from torch_geometric.data import Data
from rdkit import Chem
from rdkit.Chem import AllChem
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

def process_file(filename, output_name, target_col='target_value'):
    csv_path = f"data/raw/{filename}"
    output_path = f"data/processed/{output_name}"
    
    if not os.path.exists(csv_path):
        logger.error(f"File not found in data/raw/: {filename}. Check data generation script.")
        return

    df = pd.read_csv(csv_path)
    graphs = []
    
    if target_col not in df.columns:
        if 'rate_constant_min_1' in df.columns:
            target_col = 'rate_constant_min_1'
        else:
            logger.error(f"Target column not found in {filename}")
            return

    logger.info(f"Converting {filename} to 3D PyG graphs (target: {target_col})...")
    for _, row in df.iterrows():
        smiles = row['smiles']
        target = float(row[target_col])
        
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: 
            continue
            
        # Add explicit hydrogens to construct real physical 3D conformations
        mol = Chem.AddHs(mol)
        
        # Embed molecule in 3D space using ETKDGv3 algorithm
        embed_status = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        
        # Fallback to 2D coordinates if 3D geometry fails to optimize
        if embed_status != 0:
            AllChem.Compute2DCoords(mol)
        else:
            AllChem.MMFFOptimizeMolecule(mol)
            
        conformer = mol.GetConformer()
        
        # 1. Node features: [Atomic Number, Chiral Tag] -> dimension = 2 (matches input_dim=2)
        node_features = []
        for atom in mol.GetAtoms():
            atomic_num = atom.GetAtomicNum()
            chiral_tag = int(atom.GetChiralTag())
            node_features.append([float(atomic_num), float(chiral_tag)])
        x = torch.tensor(node_features, dtype=torch.float)
        
        # 2. Edge features: Calculating explicit 3D Euclidean distances
        edge_indices = []
        edge_attrs = []
        for bond in mol.GetBonds():
            i = bond.GetBeginAtomIdx()
            j = bond.GetEndAtomIdx()
            
            # Extract 3D coordinates from the optimized conformation
            pos_i = np.array(conformer.GetAtomPosition(i))
            pos_j = np.array(conformer.GetAtomPosition(j))
            
            # Compute physical inter-atomic spatial distance in Angstroms
            distance = np.linalg.norm(pos_i - pos_j)
            
            # Bi-directional graph building configuration
            edge_indices.extend([[i, j], [j, i]])
            edge_attrs.extend([[distance], [distance]])
            
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
        
        y = torch.tensor([target], dtype=torch.float)
        pos = torch.tensor(conformer.GetPositions(), dtype=torch.float)
        
        graphs.append(Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y, pos=pos))
        
    os.makedirs("data/processed", exist_ok=True)
    torch.save(graphs, output_path)
    logger.info(f"[+] Successfully saved: {output_path} ({len(graphs)} 3D graphs)")

if __name__ == "__main__":
    # 1. Parse Permeability 3D Graphs (TDC)
    process_file("permeability_pampa.csv", "permeability_graphs.pt", target_col="target_value")
    
    # 2. Parse Metabolic Stability 3D Graphs (TDC)
    process_file("metabolic_stability.csv", "metabolic_graphs.pt", target_col="target_value")
    
    # 3. Parse Mentor's Carbohydrates 3D Kinetics Graphs
    process_file("carbohydrates_kinetics.csv", "carbohydrates_graphs.pt", target_col="rate_constant_min_1")