# Paper_Replication_RealMLP_XGBoost

# Replication & Ablation Study: Better by Default (NeurIPS 2024)

A replication and focused ablation study of the NeurIPS 2024 paper *"Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data"* (Holzmüller et al.), benchmarking pre-tuned neural networks (`RealMLP`) against gradient-boosted decision trees across tabular datasets.

## 📄 Reference Paper
* **Paper:** [Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data](https://arxiv.org/abs/2407.04491)
* **Official Library:** [`pytabkit`](https://github.com/dholzmueller/pytabkit)

## 📂 Repository Structure
```text
├── replicate_paper/          # Core replication modules
│   ├── dataset_loader.py     # Fetches and caches tabular benchmark datasets
│   ├── preprocessing.py      # Feature encoding, scaling, and train/val/test splits
│   ├── models_mlp.py         # Pre-tuned MLP / RealMLP implementations
│   ├── models_trees.py       # Gradient-boosted tree baselines (XGBoost, LightGBM, CatBoost)
│   └── metrics.py            # Evaluation metrics (RMSE, ROC-AUC, accuracy, etc.)
├── run_focused_ablation.py   # Main script to run architectural/hyperparameter ablations
├── plot_ablation_results.py  # Generates comparison plots from ablation outputs
├── smoke_test.py             # Quick sanity check to verify environment & pipeline
├── ablation_summary.csv      # Aggregated metrics across datasets and variants
├── ablation_raw_results.json # Full per-fold / per-run experimental logs
├── ablation_results.png      # Visualization of ablation study results
