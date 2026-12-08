import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import openml

DATA_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data_cache')

def load_cached_or_fetch(task_name: str, task_id: int):
    """
    Loads dataset from local parquet cache if available, otherwise downloads from OpenML.
    """
    cache_path = os.path.join(DATA_CACHE_DIR, f"{task_name}.parquet")
    if os.path.exists(cache_path):
        df = pd.read_parquet(cache_path)
        y = df['__target__'].values
        X = df.drop(columns=['__target__'])
        return X, y
    
    # Fallback to OpenML
    task = openml.tasks.get_task(task_id, download_data=True)
    ds = task.get_dataset()
    X, y, _, _ = ds.get_data(target=task.target_name)
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)
    df = pd.DataFrame(X)
    df['__target__'] = y
    df.to_parquet(cache_path)
    return X, y

def get_verified_meta_test_datasets(include_credit_g: bool = True):
    """
    Returns verified held-out meta-test benchmark datasets from Holzmuller et al. (NeurIPS 2024):
    Table C.22 (Classification Meta-Test B_test^class):
      1. Phoneme (OpenML Task 168350, Table C.22, D.5)
      2. Credit-G (OpenML Task 168757, Table C.22, D.5) - replaces Adult Census (which belongs to meta-train)
         Alternative: QSAR-Biodeg (OpenML Task 359956, Table C.22, D.5)
    Table C.23 (Regression Meta-Test B_test^reg):
      3. California Housing (OpenML Task 361255, Table C.23, D.7)
      4. Concrete Compressive Strength (OpenML Task 361237, Table C.23, D.7)
    
    NOTE: Adult (OpenML 1590) is strictly excluded because it belongs to the meta-training set
          (download_data.py line 105, exclude_automl_class; Table C.20).
    """
    datasets = {'classification': {}, 'regression': {}}
    
    # 1. Phoneme (Classification, Binary, 5 numerical features)
    X, y = load_cached_or_fetch('phoneme', 168350)
    y_enc = LabelEncoder().fit_transform(y)
    datasets['classification']['phoneme'] = {
        'X': X, 'y': y_enc, 'type': 'classification',
        'task_id': 'OpenML:168350', 'paper_table': 'Table C.22, D.5',
        'ground_truth': {'RealMLP-TD': '0.097 ± 0.007', 'XGBoost-TD': '0.102 ± 0.007', 'MLP-D': '0.120 ± 0.013'}
    }
    
    # 2. Credit-G (Classification, Heterogeneous, 7 numerical + 13 categorical features)
    X, y = load_cached_or_fetch('credit-g', 168757)
    y_enc = LabelEncoder().fit_transform(y)
    datasets['classification']['credit-g'] = {
        'X': X, 'y': y_enc, 'type': 'classification',
        'task_id': 'OpenML:168757', 'paper_table': 'Table C.22, D.5',
        'ground_truth': {'RealMLP-TD': '0.257 ± 0.017', 'XGBoost-TD': '0.255 ± 0.013', 'MLP-D': '0.269 ± 0.017'}
    }
        
    # 3. California Housing (Regression, Numerical, 8 features)
    X, y = load_cached_or_fetch('california_housing', 361255)
    y = np.asarray(y, dtype=np.float32)
    # Cap to 10,000 samples following Grinsztajn et al. & Holzmuller et al. sample ceiling
    if len(X) > 10000:
        idx = np.random.RandomState(42).choice(len(X), 10000, replace=False)
        X = X.iloc[idx].reset_index(drop=True)
        y = y[idx]
    datasets['regression']['california_housing'] = {
        'X': X, 'y': y, 'type': 'regression',
        'task_id': 'OpenML:361255', 'paper_table': 'Table C.23, D.7',
        'ground_truth': {'RealMLP-TD': '0.420 ± 0.007', 'XGBoost-TD': '0.409 ± 0.008', 'MLP-D': '0.432 ± 0.009'}
    }
    
    # 4. Concrete Compressive Strength (Regression, Numerical, 8 features, 1030 samples)
    X, y = load_cached_or_fetch('concrete', 361237)
    y = np.asarray(y, dtype=np.float32)
    datasets['regression']['concrete'] = {
        'X': X, 'y': y, 'type': 'regression',
        'task_id': 'OpenML:361237', 'paper_table': 'Table C.23, D.7',
        'ground_truth': {'RealMLP-TD': '0.298 ± 0.025', 'XGBoost-TD': '0.298 ± 0.024', 'MLP-D': '0.323 ± 0.025'}
    }
    
    return datasets
