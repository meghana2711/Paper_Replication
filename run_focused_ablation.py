"""
Controlled Ablation Experiment: Isolating Tuning vs. Architecture on Tabular Data
NeurIPS 2024 Paper: 'Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data'
Authors: Holzmuller, Grinsztajn, Steinwart

Experimental Design:
1. Four Verified Held-Out Meta-Test Benchmark Datasets (Zero Data Leakage):
   - Phoneme (Classification, OpenML Task 168350, Table C.22, D.5)
   - Credit-G (Classification, OpenML Task 168757, Table C.22, D.5)
     * NOTE: Adult Census (OpenML 1590) is excluded because it belongs to the meta-training set.
   - California Housing (Regression, OpenML Task 361255, Table C.23, D.7)
   - Concrete Compressive Strength (Regression, OpenML Task 361237, Table C.23, D.7)

2. Controlled 3-Stage MLP Ablation Ladder:
   - Stage A: Vanilla MLP (Standard 3-layer MLP, standard PyTorch init, standard Adam lr=1e-3, constant lr)
   - Stage B: MLP-TD (Exact same standard 3-layer MLP + paper's meta-tuned training defaults:
              AdamW lr=0.03, wd=0.02, coslog4 schedule, flat_cos schedules, label smoothing, validation checkpointing)
              ==> Isolates Tuning Gains (Δ_tuning = Vanilla MLP - MLP-TD)
   - Stage C: RealMLP-TD (RealMLP architecture: PBLD Fourier continuous embeddings, NTP parametrization,
              learnable scaling layer, smooth clipping + meta-tuned training defaults)
              ==> Isolates Architectural Gains (Δ_arch = MLP-TD - RealMLP-TD)

3. Tree-Based Competitive Baseline:
   - XGBoost-TD (Paper's verified meta-tuned tree defaults from Appendix B / default_params.py)
"""

import os
import sys
import time
import json
import platform
import numpy as np
import pandas as pd
import torch
import sklearn
import xgboost
from sklearn.model_selection import train_test_split

from replicate_paper.dataset_loader import get_verified_meta_test_datasets
from replicate_paper.preprocessing import TabularPreprocessor, TargetStandardizer
from replicate_paper.models_mlp import (
    VanillaMLPClassifier, VanillaMLPRegressor,
    MLPClassifierTD, MLPRegressorTD,
    RealMLPClassifier, RealMLPRegressor,
    set_deterministic_seed
)
from replicate_paper.models_trees import XGBoostClassifierTD, XGBoostRegressorTD
from replicate_paper.metrics import classification_error, nrmse, shifted_geometric_mean

def build_xgb_dataframe(d_split: dict) -> pd.DataFrame:
    """
    Builds a mixed-dtype DataFrame for XGBoost-TD:
    - Continuous numerical and one-hot features are float32.
    - High-cardinality categorical IDs (X_cat) use pd.CategoricalDtype so XGBoost
      handles them with native categorical splits (enable_categorical=True)
      instead of ordered numerical comparisons.
    """
    cols = {}
    for i in range(d_split['X_num'].shape[1]):
        cols[f'num_{i}'] = d_split['X_num'][:, i].astype(np.float32)
    for i in range(d_split['X_onehot'].shape[1]):
        cols[f'oh_{i}'] = d_split['X_onehot'][:, i].astype(np.float32)
    for i, card in enumerate(d_split['cat_cardinalities']):
        dtype = pd.CategoricalDtype(categories=list(range(card)))
        cols[f'cat_{i}'] = pd.Categorical(d_split['X_cat'][:, i].astype(np.int64), dtype=dtype)
    return pd.DataFrame(cols)

def run_dataset_benchmark(dataset_name: str, ds_info: dict, n_splits: int = 3):
    X = ds_info['X']
    y = ds_info['y']
    task_type = ds_info['type']
    task_id = ds_info['task_id']

    print(f"\n" + "=" * 75)
    print(f" BENCHMARK: {dataset_name.upper()} | Task: {task_type.capitalize()} | {task_id}")
    print(f" Samples: {len(X)}, Features: {X.shape[1]}")
    print("=" * 75)

    models_to_run = ['Vanilla MLP', 'MLP-TD', 'RealMLP-TD', 'XGBoost-TD']
    results = {m: {'scores': [], 'runtimes': [], 'seeds': []} for m in models_to_run}
    results['_reproducibility'] = {
        'split_seeds': [42 + i * 17 for i in range(n_splits)],
        'deterministic': True,
        'xgb_categorical_mode': 'native_enable_categorical'
    }

    for split_idx in range(n_splits):
        seed = 42 + split_idx * 17
        # Set all RNG seeds (Python, NumPy, PyTorch) at the beginning of each split
        set_deterministic_seed(seed, deterministic=True)

        # 60% Train, 20% Validation, 20% Test
        X_train_val, X_test, y_train_val, y_test = train_test_split(
            X, y, test_size=0.20, random_state=seed, stratify=y if task_type == 'classification' else None
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=0.25, random_state=seed, stratify=y_train_val if task_type == 'classification' else None
        )

        # Leak-free Preprocessing: fitted STRICTLY on training split
        prep = TabularPreprocessor().fit(X_train)
        d_train = prep.transform(X_train)
        d_val = prep.transform(X_val)
        d_test = prep.transform(X_test)

        if task_type == 'regression':
            target_prep = TargetStandardizer().fit(y_train)
            y_train_s = target_prep.transform(y_train)
            y_val_s = target_prep.transform(y_val)
            y_test_s = target_prep.transform(y_test)
        else:
            y_train_s, y_val_s, y_test_s = y_train, y_val, y_test

        # Mixed-dtype DataFrame for XGBoost-TD with native categorical support
        X_tr_xgb = build_xgb_dataframe(d_train)
        X_v_xgb = build_xgb_dataframe(d_val)
        X_te_xgb = build_xgb_dataframe(d_test)
        assert list(X_tr_xgb.columns) == list(X_v_xgb.columns) == list(X_te_xgb.columns), "XGBoost column mismatch"
        assert X_tr_xgb.dtypes.equals(X_v_xgb.dtypes) and X_tr_xgb.dtypes.equals(X_te_xgb.dtypes), "XGBoost dtype mismatch"

        # Instantiate models with consistent capacity and explicit split random_state
        if task_type == 'classification':
            factories = {
                'Vanilla MLP': lambda: VanillaMLPClassifier(max_epochs=80, lr=1e-3, hidden_dim=256, random_state=seed),
                'MLP-TD': lambda: MLPClassifierTD(max_epochs=100, base_lr=0.03, base_wd=0.02, hidden_dim=256, random_state=seed),
                'RealMLP-TD': lambda: RealMLPClassifier(max_epochs=100, base_lr=0.03, use_pbld=True, act='selu', random_state=seed),
                'XGBoost-TD': lambda: XGBoostClassifierTD(n_estimators=500, random_state=seed, enable_categorical=True)
            }
        else:
            factories = {
                'Vanilla MLP': lambda: VanillaMLPRegressor(max_epochs=80, lr=1e-3, hidden_dim=256, random_state=seed),
                'MLP-TD': lambda: MLPRegressorTD(max_epochs=100, base_lr=0.03, base_wd=0.02, hidden_dim=256, random_state=seed),
                'RealMLP-TD': lambda: RealMLPRegressor(max_epochs=100, base_lr=0.03, use_pbld=True, act='mish', clamp_output=True, random_state=seed),
                'XGBoost-TD': lambda: XGBoostRegressorTD(n_estimators=500, random_state=seed, enable_categorical=True)
            }

        split_scores = {}
        for m_name in models_to_run:
            set_deterministic_seed(seed, deterministic=True)
            model = factories[m_name]()
            t0 = time.time()

            # Train model
            if m_name == 'Vanilla MLP':
                model.fit(d_train['X_num'], d_train['X_cat'], d_train['cat_cardinalities'], y_train_s,
                          X_onehot=d_train['X_onehot'])
                preds = model.predict(d_test['X_num'], d_test['X_cat'], X_onehot=d_test['X_onehot'])
            elif m_name in ('MLP-TD', 'RealMLP-TD'):
                model.fit(d_train['X_num'], d_train['X_cat'], d_train['cat_cardinalities'], y_train_s,
                          d_val['X_num'], d_val['X_cat'], y_val_s,
                          X_onehot=d_train['X_onehot'], X_val_onehot=d_val['X_onehot'])
                preds = model.predict(d_test['X_num'], d_test['X_cat'], X_onehot=d_test['X_onehot'])
            elif m_name == 'XGBoost-TD':
                model.fit(X_tr_xgb, y_train_s, eval_set=[(X_v_xgb, y_val_s)])
                preds = model.predict(X_te_xgb)

            dur = time.time() - t0

            # Evaluate test performance
            if task_type == 'classification':
                err = classification_error(y_test_s, preds)
            else:
                preds_orig = target_prep.inverse_transform(preds)
                err = nrmse(y_test, preds_orig)

            results[m_name]['scores'].append(float(err))
            results[m_name]['runtimes'].append(float(dur))
            results[m_name]['seeds'].append(int(seed))
            split_scores[m_name] = err

        print(f" Split {split_idx+1}/{n_splits} | Vanilla: {split_scores['Vanilla MLP']:.4f} | MLP-TD: {split_scores['MLP-TD']:.4f} | RealMLP-TD: {split_scores['RealMLP-TD']:.4f} | XGB-TD: {split_scores['XGBoost-TD']:.4f}")

    return results

def main():
    print("=" * 80)
    print("  NEURIPS 2024 TABULAR REPRODUCTION: CONTROLLED MLP ABLATION & BENCHMARK")
    print("  Models: Vanilla MLP -> MLP-TD -> RealMLP-TD vs. XGBoost-TD")
    print("  Benchmarks: Held-Out Meta-Test Suites (Zero Overfitting / Leakage)")
    print("=" * 80)

    # 1. Load Verified Held-Out Meta-Test Datasets
    meta_test_ds = get_verified_meta_test_datasets(include_credit_g=True)

    all_raw_results = {}
    summary_rows = []
    models = ['Vanilla MLP', 'MLP-TD', 'RealMLP-TD', 'XGBoost-TD']

    # 2. Execute on Classification Benchmarks
    for d_name, ds_info in meta_test_ds['classification'].items():
        res = run_dataset_benchmark(d_name, ds_info, n_splits=3)
        all_raw_results[d_name] = res

    # 3. Execute on Regression Benchmarks
    for d_name, ds_info in meta_test_ds['regression'].items():
        res = run_dataset_benchmark(d_name, ds_info, n_splits=3)
        all_raw_results[d_name] = res

    # 4. Record Environment & Experimental Configuration Metadata
    all_raw_results['__environment__'] = {
        'os': platform.platform(),
        'python_version': platform.python_version(),
        'torch_version': torch.__version__,
        'cuda_available': bool(torch.cuda.is_available()),
        'sklearn_version': sklearn.__version__,
        'pandas_version': pd.__version__,
        'numpy_version': np.__version__,
        'xgboost_version': xgboost.__version__,
        'dataloader_num_workers': 0,
        'deterministic_algorithms': True,
        'xgb_tree_method': 'hist',
        'xgb_enable_categorical': True,
        'adaptations': {
            'n_splits': 3,
            'split_seeds': [42, 59, 76],
            'vanilla_mlp_max_epochs': 80,
            'tuned_mlp_max_epochs': 100,
            'mlp_td_and_realmlp_shared_lr': 0.03,
            'xgboost_n_estimators': 500,
            'california_housing_sample_cap': 10000
        }
    }

    # 5. Compile and Display Detailed Results Table
    print("\n\n" + "=" * 90)
    print("                       CONTROLLED ABLATION RESULTS SUMMARY")
    print("=" * 90)
    header = f"{'Dataset':<20} | {'Vanilla MLP':<12} | {'MLP-TD':<12} | {'RealMLP-TD':<12} | {'XGBoost-TD':<12} | {'Δ_tuning':<10} | {'Δ_arch':<10}"
    print(header)
    print("-" * len(header))

    all_ds = {**meta_test_ds['classification'], **meta_test_ds['regression']}

    for d_name, d_res in all_raw_results.items():
        if d_name.startswith('__'):
            continue
        ds_info = all_ds[d_name]
        t_type = ds_info['type']
        gt = ds_info.get('ground_truth', {})

        means = {m: np.mean(d_res[m]['scores']) for m in models}
        stds = {m: np.std(d_res[m]['scores']) for m in models}
        rts = {m: np.mean(d_res[m]['runtimes']) for m in models}

        # Δ_tuning = Vanilla MLP error - MLP-TD error (positive means tuning reduced error / improved model)
        delta_tuning = means['Vanilla MLP'] - means['MLP-TD']
        # Δ_arch = MLP-TD error - RealMLP-TD error (positive means architecture reduced error / improved model)
        delta_arch = means['MLP-TD'] - means['RealMLP-TD']

        print(f"{d_name:<20} | {means['Vanilla MLP']:<12.4f} | {means['MLP-TD']:<12.4f} | {means['RealMLP-TD']:<12.4f} | {means['XGBoost-TD']:<12.4f} | {delta_tuning:<+10.4f} | {delta_arch:<+10.4f}")

        row = {
            'Dataset': d_name,
            'Task_Type': t_type,
            'OpenML_Task_ID': ds_info['task_id'],
            'Metric': 'Classification Error' if t_type == 'classification' else 'nRMSE',
            'Vanilla_MLP_Mean': round(means['Vanilla MLP'], 4),
            'Vanilla_MLP_Std': round(stds['Vanilla MLP'], 4),
            'Vanilla_MLP_Time_s': round(rts['Vanilla MLP'], 2),
            'MLP_TD_Mean': round(means['MLP-TD'], 4),
            'MLP_TD_Std': round(stds['MLP-TD'], 4),
            'MLP_TD_Time_s': round(rts['MLP-TD'], 2),
            'RealMLP_TD_Mean': round(means['RealMLP-TD'], 4),
            'RealMLP_TD_Std': round(stds['RealMLP-TD'], 4),
            'RealMLP_TD_Time_s': round(rts['RealMLP-TD'], 2),
            'XGBoost_TD_Mean': round(means['XGBoost-TD'], 4),
            'XGBoost_TD_Std': round(stds['XGBoost-TD'], 4),
            'XGBoost_TD_Time_s': round(rts['XGBoost-TD'], 2),
            'Delta_Tuning_Gain': round(delta_tuning, 4),
            'Delta_Arch_Gain': round(delta_arch, 4),
            'Paper_RealMLP_GroundTruth': gt.get('RealMLP-TD', 'N/A'),
            'Paper_XGBoost_GroundTruth': gt.get('XGBoost-TD', 'N/A'),
            'Paper_MLP_D_GroundTruth': gt.get('MLP-D', 'N/A')
        }
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv('ablation_summary.csv', index=False)
    print("\nSaved comprehensive results to 'ablation_summary.csv' and 'ablation_raw_results.json'.")

    # 6. Shifted Geometric Mean (SGM_eps=0.01) Aggregate
    print("\n" + "=" * 60)
    print(" SHIFTED GEOMETRIC MEAN AGGREGATE SCORES (SGM eps=0.01)")
    print("=" * 60)
    sgm_summary = {'classification': {}, 'regression': {}}
    for t_type, t_group in [('Classification', meta_test_ds['classification']), ('Regression', meta_test_ds['regression'])]:
        print(f"\n--- {t_type} SGM ---")
        for m in models:
            errs = [all_raw_results[d][m]['scores'] for d in t_group]
            sgm_val = shifted_geometric_mean(np.array(errs), eps=0.01)
            sgm_summary[t_type.lower()][m] = round(float(sgm_val), 6)
            print(f"  {m:<16}: {sgm_val:.4f}")

    all_raw_results['__sgm_summary__'] = sgm_summary
    with open('ablation_raw_results.json', 'w') as f:
        json.dump(all_raw_results, f, indent=2)
    print("\nUpdated 'ablation_raw_results.json' with environment info and SGM summary.")

if __name__ == '__main__':
    main()
