from __future__ import annotations
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.DataStructs import ConvertToNumpyArray

logger = logging.getLogger(__name__)


def smiles_to_molecule(smiles: str) -> Optional[Chem.Mol]:
    if pd.isna(smiles):
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol if mol is not None else None
    except Exception:
        return None


def generate_morgan_fingerprint(
    mol: Chem.Mol,
    radius: int = 2,
    n_bits: int = 2048,
) -> np.ndarray:
    fingerprint = AllChem.GetMorganFingerprintAsBitVect(
        mol, radius=radius, nBits=n_bits
    )
    array = np.zeros(n_bits, dtype=np.uint8)
    ConvertToNumpyArray(fingerprint, array)
    return array


def generate_fingerprints(
    data: pd.DataFrame,
    smiles_column: str = "smiles",
    radius: int = 2,
    n_bits: int = 2048,
    drop_invalid: bool = True,
) -> pd.DataFrame:
    if smiles_column not in data.columns:
        raise ValueError(f"Column '{smiles_column}' not found.")

    logger.info("Generating Morgan fingerprints...")

    fingerprints = []
    valid_indices = []
    invalid_counter = 0

    iterator = tqdm(
        enumerate(data[smiles_column]),
        total=len(data),
        desc="Fingerprints",
    )

    for index, smiles in iterator:
        mol = smiles_to_molecule(smiles)

        if mol is None:
            invalid_counter += 1
            if not drop_invalid:
                fingerprints.append(np.zeros(n_bits, dtype=np.uint8))
                valid_indices.append(index)
            continue

        fingerprint = generate_morgan_fingerprint(mol, radius, n_bits)
        fingerprints.append(fingerprint)
        valid_indices.append(index)

    logger.info("Valid molecules : %d", len(valid_indices))
    logger.info("Invalid molecules : %d", invalid_counter)

    fingerprint_columns = [f"FP_{i}" for i in range(n_bits)]
    fingerprint_df = pd.DataFrame(fingerprints, columns=fingerprint_columns)

    result = data.iloc[valid_indices].reset_index(drop=True).copy()
    result = pd.concat([result, fingerprint_df], axis=1)

    logger.info("Fingerprint matrix shape: %s", fingerprint_df.shape)
    return result


def save_fingerprints(data: pd.DataFrame, output_path: str) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    logger.info("Saved fingerprints to %s", output_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    input_file = Path("data/processed/BBBP_clean.csv")
    output_file = Path("data/processed/BBBP_fingerprints.csv")

    logger.info("Loading data...")
    try:
        dataframe = pd.read_csv(input_file)
    except FileNotFoundError:
        logger.error("Preprocessed file not found. Run preprocessing.py first!")
        exit(1)

    dataframe = generate_fingerprints(data=dataframe)

    save_fingerprints(dataframe, output_file)
    logger.info("Done.")