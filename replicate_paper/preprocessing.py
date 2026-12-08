import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

def smooth_clip(x: np.ndarray) -> np.ndarray:
    """
    Smooth clipping function f(x) = x / sqrt(1 + (x/3)^2)
    As x -> +-inf, f(x) -> +-3 smoothly.
    """
    return x / np.sqrt(1.0 + (x / 3.0) ** 2)

class TabularPreprocessor(BaseEstimator, TransformerMixin):
    """
    Data Preprocessing pipeline following Holzmuller et al. (NeurIPS 2024):
    1. Continuous numerical features -> median centering + RobustScaler (q75 - q25,
       or MinMax fallback q100 - q0), followed by smooth clipping f(x) = x / sqrt(1 + (x/3)^2).
       Returned separately in 'X_num' so PBLD applies only to continuous features.
    2. Binary and small categorical features (<= cat_threshold distinct values) ->
       encoded to {-1, 1} (binary) or one-hot vectors without smooth clipping or PBLD.
       Returned separately in 'X_onehot'.
    3. Categorical features with > cat_threshold values -> ordinal encoded (1-indexed,
       0 reserved for missing/unknown) for entity embedding layers. Returned in 'X_cat'.
    """
    def __init__(self, cat_threshold: int = 9):
        self.cat_threshold = cat_threshold
        self.num_cols = []
        self.cat_small_cols = []
        self.cat_large_cols = []
        self.scaling_params = {} # col -> (median, scale_factor)
        self.cat_vocab = {} # col -> dict mapping val to idx
        self.onehot_categories = {} # col -> list of unique values

    def fit(self, X: pd.DataFrame, y=None):
        X = pd.DataFrame(X)
        self.num_cols = []
        self.cat_small_cols = []
        self.cat_large_cols = []

        for col in X.columns:
            if pd.api.types.is_numeric_dtype(X[col]):
                n_unique = X[col].nunique(dropna=True)
                if n_unique <= 2:
                    self.cat_small_cols.append(col)
                else:
                    self.num_cols.append(col)
            else:
                n_unique = X[col].nunique(dropna=True)
                if n_unique <= self.cat_threshold:
                    self.cat_small_cols.append(col)
                else:
                    self.cat_large_cols.append(col)

        # Fit numerical scaling parameters strictly on training data
        for col in self.num_cols:
            vals = X[col].dropna().values
            if len(vals) == 0:
                q0, q25, q50, q75, q100 = 0, 0, 0, 0, 0
            else:
                q0, q25, q50, q75, q100 = np.percentile(vals, [0, 25, 50, 75, 100])

            if q75 != q25:
                scale = 1.0 / (q75 - q25)
            elif q100 != q0:
                scale = 2.0 / (q100 - q0)
            else:
                scale = 0.0
            self.scaling_params[col] = (q50, scale)

        # Fit small categorical one-hot mappings
        for col in self.cat_small_cols:
            vals = X[col].dropna().unique()
            self.onehot_categories[col] = sorted(list(vals))

        # Fit large categorical ordinal mappings (1-indexed, 0 reserved for missing/unknown)
        for col in self.cat_large_cols:
            vals = X[col].dropna().unique()
            self.cat_vocab[col] = {val: idx + 1 for idx, val in enumerate(sorted(list(vals)))}

        return self

    def transform(self, X: pd.DataFrame) -> dict:
        X = pd.DataFrame(X)
        processed_num = []
        processed_onehot = []

        # 1. Continuous numerical features (for PBLD in RealMLP)
        for col in self.num_cols:
            vals = X[col].fillna(self.scaling_params[col][0]).values.astype(np.float32)
            q50, scale = self.scaling_params[col]
            scaled = (vals - q50) * scale
            clipped = smooth_clip(scaled)
            processed_num.append(clipped[:, None])

        num_matrix = np.hstack(processed_num) if len(processed_num) > 0 else np.zeros((len(X), 0), dtype=np.float32)

        # 2. Binary & one-hot categorical features (bypass PBLD)
        for col in self.cat_small_cols:
            cats = self.onehot_categories[col]
            col_vals = X[col].values
            if len(cats) <= 2:
                # Binary -> single feature in {-1, 1} (0 if missing)
                c0 = cats[0] if len(cats) > 0 else None
                c1 = cats[1] if len(cats) > 1 else None
                encoded = np.zeros(len(X), dtype=np.float32)
                if c0 is not None:
                    encoded[col_vals == c0] = -1.0
                if c1 is not None:
                    encoded[col_vals == c1] = 1.0
                processed_onehot.append(encoded[:, None])
            else:
                # One-hot encoding in {0, 1}
                for cat in cats:
                    encoded = np.where(col_vals == cat, 1.0, 0.0).astype(np.float32)
                    processed_onehot.append(encoded[:, None])

        onehot_matrix = np.hstack(processed_onehot) if len(processed_onehot) > 0 else np.zeros((len(X), 0), dtype=np.float32)

        # 3. High-cardinality categorical features (for entity embeddings)
        cat_matrix = []
        for col in self.cat_large_cols:
            vocab = self.cat_vocab[col]
            mapped = [vocab.get(val, 0) for val in X[col].values]
            cat_matrix.append(np.array(mapped, dtype=np.int64)[:, None])

        cat_matrix = np.hstack(cat_matrix) if len(cat_matrix) > 0 else np.zeros((len(X), 0), dtype=np.int64)

        return {
            'X_num': num_matrix,
            'X_onehot': onehot_matrix,
            'X_cat': cat_matrix,
            'cat_cardinalities': [len(self.cat_vocab[col]) + 1 for col in self.cat_large_cols]
        }

class TargetStandardizer:
    """Standardizes target values for regression tasks (mean=0, std=1)."""
    def __init__(self):
        self.mean = 0.0
        self.std = 1.0

    def fit(self, y: np.ndarray):
        self.mean = float(np.mean(y))
        self.std = float(np.std(y))
        if self.std < 1e-8:
            self.std = 1.0
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        return (y - self.mean) / self.std

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        return y * self.std + self.mean
