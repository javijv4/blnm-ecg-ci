"""
I/O module for handling pickle and CSV files.
"""

import pickle
import pandas as pd
import numpy as np


def read_pkl(path_to_file: str) -> dict:
    """
    Read raw file with `pkl` extension.
    
    Parameters:
    -----------
    path_to_file : str
        Path to the pickle file
        
    Returns:
    --------
    dict
        Dictionary loaded from pickle file
    """
    with open(path_to_file, "rb") as f:
        r = pickle.load(f)
    return r


def save_pkl(path_to_file: str, dataset: dict):
    """
    Read dict to `pkl` file.
    
    Parameters:
    -----------
    path_to_file : str
        Path to save the pickle file
    dataset : dict
        Dictionary to save
    """
    with open(path_to_file, "wb") as f:
        pickle.dump(dataset, f)


def write_csv(path_to_file: str, object_df: pd.DataFrame, header: bool = True):
    """
    Save dataframe in a file with `csv` extension.
    
    Parameters:
    -----------
    path_to_file : str
        Path to save the CSV file
    object_df : pd.DataFrame
        DataFrame to save
    header : bool, optional
        Whether to write header row (default: True)
    """
    object_df.to_csv(path_to_file, index=False, header=header)


def read_csv(path_to_file: str, header: bool = True) -> np.ndarray:
    """
    Read file with `csv` extension into a 2D matrix.
    
    Parameters:
    -----------
    path_to_file : str
        Path to the CSV file
    header : bool, optional
        Whether the CSV has a header row (default: True)
        
    Returns:
    --------
    np.ndarray
        2D matrix from CSV file
    """
    df = pd.read_csv(path_to_file, header=0 if header else None)
    return df.values.astype(float)
