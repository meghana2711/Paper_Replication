import numpy as np
import xgboost as xgb

class XGBoostClassifierTD:
    """
    XGBoost with Tuned Defaults (XGB-TD) for Classification.
    Hyperparameters from NeurIPS 2024 paper (pytabkit/models/sklearn/default_params.py - XGB_TD_CLASS):
    - Paper defaults: n_estimators=1000, early_stopping_rounds=300
    - Wrapper defaults: n_estimators=1000, early_stopping_rounds=50 (runner uses n_estimators=500)
    - learning_rate: 0.08
    - max_depth: 6
    - colsample_bylevel: 0.9
    - subsample: 0.65
    - min_child_weight: 5e-6
    - reg_lambda: 0.0
    - tree_method: 'hist', max_bin: 256, enable_categorical: True
    """
    def __init__(self, n_estimators: int = 1000, learning_rate: float = 0.08, max_depth: int = 6,
                 subsample: float = 0.65, colsample_bylevel: float = 0.9, min_child_weight: float = 5e-6,
                 reg_lambda: float = 0.0, early_stopping_rounds: int = 50, random_state: int = 42,
                 enable_categorical: bool = True):
        self.params = {
            'n_estimators': n_estimators,
            'learning_rate': learning_rate,
            'max_depth': max_depth,
            'subsample': subsample,
            'colsample_bylevel': colsample_bylevel,
            'min_child_weight': min_child_weight,
            'reg_lambda': reg_lambda,
            'max_bin': 256,
            'tree_method': 'hist',
            'enable_categorical': enable_categorical,
            'random_state': random_state
        }
        self.early_stopping_rounds = early_stopping_rounds
        self.model = None

    def fit(self, X, y: np.ndarray, eval_set=None):
        n_classes = len(np.unique(y))
        metric = 'mlogloss' if n_classes > 2 else 'logloss'
        self.params['eval_metric'] = metric
        self.model = xgb.XGBClassifier(**self.params, early_stopping_rounds=self.early_stopping_rounds if eval_set else None)
        if eval_set:
            self.model.fit(X, y, eval_set=eval_set, verbose=False)
        else:
            self.model.fit(X, y, verbose=False)
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)

class XGBoostRegressorTD:
    """
    XGBoost with Tuned Defaults (XGB-TD) for Regression.
    Hyperparameters from NeurIPS 2024 paper (pytabkit/models/sklearn/default_params.py - XGB_TD_REG):
    - Paper defaults: n_estimators=1000, early_stopping_rounds=300
    - Wrapper defaults: n_estimators=1000, early_stopping_rounds=50 (runner uses n_estimators=500)
    - learning_rate: 0.05
    - max_depth: 9
    - subsample: 0.7
    - min_child_weight: 2.0
    - reg_lambda: 0.0
    - tree_method: 'hist', max_bin: 256, enable_categorical: True
    """
    def __init__(self, n_estimators: int = 1000, learning_rate: float = 0.05, max_depth: int = 9,
                 subsample: float = 0.7, min_child_weight: float = 2.0, reg_lambda: float = 0.0,
                 early_stopping_rounds: int = 50, random_state: int = 42,
                 enable_categorical: bool = True):
        self.params = {
            'n_estimators': n_estimators,
            'learning_rate': learning_rate,
            'max_depth': max_depth,
            'subsample': subsample,
            'min_child_weight': min_child_weight,
            'reg_lambda': reg_lambda,
            'max_bin': 256,
            'tree_method': 'hist',
            'enable_categorical': enable_categorical,
            'random_state': random_state,
            'eval_metric': 'rmse'
        }
        self.early_stopping_rounds = early_stopping_rounds
        self.model = None

    def fit(self, X, y: np.ndarray, eval_set=None):
        self.model = xgb.XGBRegressor(**self.params, early_stopping_rounds=self.early_stopping_rounds if eval_set else None)
        if eval_set:
            self.model.fit(X, y, eval_set=eval_set, verbose=False)
        else:
            self.model.fit(X, y, verbose=False)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)
