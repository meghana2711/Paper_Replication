from typing import Optional
import numpy as np

def classification_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Classification error: 1.0 - Accuracy."""
    return float(np.mean(y_true != y_pred))

def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Normalized RMSE: RMSE / std(y_true) = sqrt(1 - R^2).
    """
    std_y = float(np.std(y_true))
    if std_y < 1e-8:
        std_y = 1.0
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    return rmse / std_y

def shifted_geometric_mean(errors: np.ndarray, eps: float = 0.01, weights: Optional[np.ndarray] = None) -> float:
    """
    Shifted Geometric Mean SGM_eps:
    SGM_eps = exp( sum_i w_i * (1/N_splits) * sum_j log(err_ij + eps) )
    errors shape: (N_datasets, N_splits)
    """
    errors = np.asarray(errors)
    if errors.ndim == 1:
        errors = errors[:, None]
        
    n_datasets, n_splits = errors.shape
    if weights is None:
        weights = np.ones(n_datasets) / float(n_datasets)
    else:
        weights = weights / np.sum(weights)
        
    log_errors = np.log(np.maximum(errors, 0.0) + eps)
    avg_log_per_dataset = np.mean(log_errors, axis=1)
    sgm = float(np.exp(np.sum(weights * avg_log_per_dataset)))
    return sgm
