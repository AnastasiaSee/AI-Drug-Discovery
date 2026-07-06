from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import kagglehub
import pandas as pd
from rdkit import Chem

logger = logging.getLogger(__name__)


def download_kaggle_dataset() -> Path:
    """Download BBBP dataset from Kaggle"""
    logger.info("Downloading BBBP dataset from Kaggle...")
    path = kagglehub.dataset_download("priyanagda/bbbp-smiles")
    dataset_path = Path(path)
    logger.info("Dataset downloaded to: %s", dataset_path)
    return dataset_path


# --------------------------------------------------------
# Validate dataframe
# --------------------------------------------------------

def check_columns(
    data: pd.DataFrame,
    smiles_column: str = "smiles",
) -> None:
    if smiles_column not in data.columns:
        raise ValueError(f"Column '{smiles_column}' is missing.")


# --------------------------------------------------------
# Remove duplicates
# --------------------------------------------------------

def remove_duplicates(data: pd.DataFrame) -> pd.DataFrame:
    before = len(data)
    data = data.drop_duplicates(ignore_index=True)
    logger.info("Removed %d duplicated rows.", before - len(data))
    return data


# --------------------------------------------------------
# Remove missing SMILES
# --------------------------------------------------------

def remove_missing_smiles(
    data: pd.DataFrame,
    smiles_column: str = "smiles",
) -> pd.DataFrame:
    before = len(data)
    data = (
        data
        .dropna(subset=[smiles_column])
        .loc[lambda x: x[smiles_column].str.strip() != ""]
        .reset_index(drop=True)
    )
    logger.info("Removed %d empty SMILES.", before - len(data))
    return data


# --------------------------------------------------------
# Validate molecules
# --------------------------------------------------------

def validate_smiles(
    data: pd.DataFrame,
    smiles_column: str = "smiles",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    mols = data[smiles_column].apply(Chem.MolFromSmiles)
    mask = mols.notnull()
    valid = data.loc[mask].reset_index(drop=True)
    invalid = data.loc[~mask].reset_index(drop=True)

    logger.info("Valid molecules: %d", len(valid))
    logger.info("Invalid molecules: %d", len(invalid))
    return valid, invalid


# --------------------------------------------------------
# Full pipeline
# --------------------------------------------------------

def preprocess_dataset(
    data: pd.DataFrame,
    smiles_column: str = "smiles",
):
    check_columns(data, smiles_column)
    data = remove_duplicates(data)
    data = remove_missing_smiles(data, smiles_column)
    valid, invalid = validate_smiles(data, smiles_column)
    return valid, invalid


def save_preprocessed_data(data: pd.DataFrame, output_path: str) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_path, index=False)
    logger.info("Saved preprocessed data to %s", output_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    dataset_dir = download_kaggle_dataset()
    csv_files = list(dataset_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError("No CSV file found in downloaded dataset")
    
    input_file = csv_files[0]
    output_file = Path("data/processed/BBBP_clean.csv")

    logger.info("Loading data from %s...", input_file)
    df = pd.read_csv(input_file)

    valid_df, invalid_df = preprocess_dataset(df)

    save_preprocessed_data(valid_df, output_file)

    if len(invalid_df) > 0:
        save_preprocessed_data(invalid_df, "data/processed/BBBP_invalid.csv")

    logger.info("Preprocessing completed successfully.")