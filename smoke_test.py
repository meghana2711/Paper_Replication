"""
Smoke test to verify that all 4 models (Vanilla MLP, MLP-TD, RealMLP-TD, XGBoost-TD)
execute cleanly on both classification and regression, including:
- separated continuous, one-hot categorical, and embedded categorical inputs
- parametric SELU (classification) and Mish (regression) activations
- data-dependent initialization (std + he+5)
- regression output clamping
- deterministic reproducibility with fixed random_state
- XGBoost native categorical feature handling (pd.Categorical + enable_categorical=True)
"""
import numpy as np
import pandas as pd
from replicate_paper.models_mlp import (
    VanillaMLPClassifier, VanillaMLPRegressor,
    MLPClassifierTD, MLPRegressorTD,
    RealMLPClassifier, RealMLPRegressor
)
from replicate_paper.models_trees import XGBoostClassifierTD, XGBoostRegressorTD

def _build_xgb_df(X_num, X_onehot, X_cat, cards):
    cols = {}
    for i in range(X_num.shape[1]):
        cols[f'num_{i}'] = X_num[:, i].astype(np.float32)
    for i in range(X_onehot.shape[1]):
        cols[f'oh_{i}'] = X_onehot[:, i].astype(np.float32)
    for i, card in enumerate(cards):
        dtype = pd.CategoricalDtype(categories=list(range(card)))
        cols[f'cat_{i}'] = pd.Categorical(X_cat[:, i].astype(np.int64), dtype=dtype)
    return pd.DataFrame(cols)

def smoke_test():
    rng = np.random.RandomState(42)
    print("Testing Classification Models...")
    X_num = rng.randn(50, 4).astype(np.float32)
    X_onehot = rng.randint(0, 2, size=(50, 3)).astype(np.float32)
    X_cat = rng.randint(0, 3, size=(50, 2)).astype(np.int64)
    y_class = rng.randint(0, 2, size=50)

    # 1. Vanilla MLP
    v_clf = VanillaMLPClassifier(max_epochs=2, hidden_dim=32, random_state=42)
    v_clf.fit(X_num, X_cat, [3, 3], y_class, X_onehot=X_onehot)
    preds = v_clf.predict(X_num, X_cat, X_onehot=X_onehot)
    print("  [OK] VanillaMLPClassifier, preds shape:", preds.shape)

    # 2. MLP-TD
    m_clf = MLPClassifierTD(max_epochs=2, hidden_dim=32, random_state=42)
    m_clf.fit(X_num, X_cat, [3, 3], y_class, X_num[:10], X_cat[:10], y_class[:10],
              X_onehot=X_onehot, X_val_onehot=X_onehot[:10])
    preds = m_clf.predict(X_num, X_cat, X_onehot=X_onehot)
    print("  [OK] MLPClassifierTD, preds shape:", preds.shape)

    # 3. RealMLP-TD (SELU parametric activation, PBLD only on X_num, deterministic)
    r_clf1 = RealMLPClassifier(max_epochs=2, base_lr=0.03, use_pbld=True, act='selu', random_state=42)
    r_clf1.fit(X_num, X_cat, [3, 3], y_class, X_num[:10], X_cat[:10], y_class[:10],
               X_onehot=X_onehot, X_val_onehot=X_onehot[:10])
    assert r_clf1.model.pbld.num_features == 4, "PBLD must only encode continuous features"
    assert r_clf1.model.act1.act == 'selu', "Classification RealMLP must use SELU"
    probs1 = r_clf1.predict_proba(X_num, X_cat, X_onehot=X_onehot)

    r_clf2 = RealMLPClassifier(max_epochs=2, base_lr=0.03, use_pbld=True, act='selu', random_state=42)
    r_clf2.fit(X_num, X_cat, [3, 3], y_class, X_num[:10], X_cat[:10], y_class[:10],
               X_onehot=X_onehot, X_val_onehot=X_onehot[:10])
    probs2 = r_clf2.predict_proba(X_num, X_cat, X_onehot=X_onehot)
    assert np.allclose(probs1, probs2, atol=1e-6), "Fixed random_state must be deterministic"
    print("  [OK] RealMLPClassifier (SELU + PBLD on num only + deterministic), preds shape:", probs1.shape)

    # 4. XGBoost-TD (native categorical DataFrame)
    X_xgb = _build_xgb_df(X_num, X_onehot, X_cat, [3, 3])
    xgb_clf = XGBoostClassifierTD(n_estimators=10, random_state=42, enable_categorical=True)
    xgb_clf.fit(X_xgb, y_class, eval_set=[(X_xgb.iloc[:10], y_class[:10])])
    preds = xgb_clf.predict(X_xgb)
    print("  [OK] XGBoostClassifierTD (native categorical), preds shape:", preds.shape)

    print("\nTesting Regression Models...")
    y_reg = rng.randn(50).astype(np.float32)

    v_reg = VanillaMLPRegressor(max_epochs=2, hidden_dim=32, random_state=42)
    v_reg.fit(X_num, X_cat, [3, 3], y_reg, X_onehot=X_onehot)
    preds = v_reg.predict(X_num, X_cat, X_onehot=X_onehot)
    print("  [OK] VanillaMLPRegressor, preds shape:", preds.shape)

    m_reg = MLPRegressorTD(max_epochs=2, hidden_dim=32, random_state=42)
    m_reg.fit(X_num, X_cat, [3, 3], y_reg, X_num[:10], X_cat[:10], y_reg[:10],
              X_onehot=X_onehot, X_val_onehot=X_onehot[:10])
    preds = m_reg.predict(X_num, X_cat, X_onehot=X_onehot)
    print("  [OK] MLPRegressorTD, preds shape:", preds.shape)

    r_reg = RealMLPRegressor(max_epochs=2, base_lr=0.03, use_pbld=True, act='mish', clamp_output=True, random_state=42)
    r_reg.fit(X_num, X_cat, [3, 3], y_reg, X_num[:10], X_cat[:10], y_reg[:10],
              X_onehot=X_onehot, X_val_onehot=X_onehot[:10])
    assert r_reg.model.act1.act == 'mish', "Regression RealMLP must use Mish"
    preds = r_reg.predict(X_num * 100.0, X_cat, X_onehot=X_onehot)
    assert np.all(preds >= r_reg.y_min - 1e-6) and np.all(preds <= r_reg.y_max + 1e-6), "Output must be clamped"
    print("  [OK] RealMLPRegressor (Mish + output clamping), preds shape:", preds.shape)

    xgb_reg = XGBoostRegressorTD(n_estimators=10, random_state=42, enable_categorical=True)
    xgb_reg.fit(X_xgb, y_reg, eval_set=[(X_xgb.iloc[:10], y_reg[:10])])
    preds = xgb_reg.predict(X_xgb)
    print("  [OK] XGBoostRegressorTD (native categorical), preds shape:", preds.shape)

    print("\nALL SMOKE TESTS PASSED CLEANLY!")

if __name__ == '__main__':
    smoke_test()
