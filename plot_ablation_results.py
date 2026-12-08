"""
Generates publication-quality ablation visualization figures:
1. Panel A: Classification Error (Phoneme, Credit-G)
2. Panel B: Regression nRMSE (California Housing, Concrete)
3. Panel C: Decomposition of Tuning Gains (Δ_tuning) vs Architectural Gains (Δ_arch)
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Load empirical summary
df = pd.read_csv('ablation_summary.csv')

# Set aesthetic style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.5), dpi=300)

models = ['Vanilla MLP', 'MLP-TD', 'RealMLP-TD', 'XGBoost-TD']
palette = ['#8da0cb', '#4daf4a', '#e41a1c', '#377eb8']

# 1. Classification Panel
class_df = df[df['Task_Type'] == 'classification']
x = np.arange(len(class_df))
width = 0.18

for idx, m in enumerate(models):
    m_col = m.replace(' ', '_').replace('-', '_') + '_Mean'
    std_col = m.replace(' ', '_').replace('-', '_') + '_Std'
    vals = class_df[m_col].values
    errs = class_df[std_col].values
    ax1.bar(x + idx * width, vals, width, yerr=errs, capsize=4, label=m, color=palette[idx], alpha=0.9, edgecolor='black', linewidth=0.8)

ax1.set_title('Classification Benchmark (Error Rate ↓)', fontsize=13, fontweight='bold', pad=12)
ax1.set_xticks(x + 1.5 * width)
ax1.set_xticklabels([d.replace('_', ' ').capitalize() for d in class_df['Dataset']], fontsize=11, fontweight='semibold')
ax1.set_ylabel('Classification Error (1 - Acc)', fontsize=11)
ax1.set_ylim(0.0, 0.35)
ax1.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9.5)

# 2. Regression Panel
reg_df = df[df['Task_Type'] == 'regression']
x_reg = np.arange(len(reg_df))

for idx, m in enumerate(models):
    m_col = m.replace(' ', '_').replace('-', '_') + '_Mean'
    std_col = m.replace(' ', '_').replace('-', '_') + '_Std'
    vals = reg_df[m_col].values
    errs = reg_df[std_col].values
    ax2.bar(x_reg + idx * width, vals, width, yerr=errs, capsize=4, label=m, color=palette[idx], alpha=0.9, edgecolor='black', linewidth=0.8)

ax2.set_title('Regression Benchmark (nRMSE ↓)', fontsize=13, fontweight='bold', pad=12)
ax2.set_xticks(x_reg + 1.5 * width)
ax2.set_xticklabels([d.replace('_', ' ').capitalize() for d in reg_df['Dataset']], fontsize=11, fontweight='semibold')
ax2.set_ylabel('Normalized RMSE (nRMSE)', fontsize=11)
ax2.set_ylim(0.0, 0.55)
ax2.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9.5)

# 3. Ablation Decomposition Panel
# Δ_tuning vs Δ_arch across all 4 datasets
datasets_all = df['Dataset'].tolist()
x_all = np.arange(len(datasets_all))
w_dec = 0.35

delta_tuning = df['Delta_Tuning_Gain'].values
delta_arch = df['Delta_Arch_Gain'].values

b1 = ax3.bar(x_all - w_dec/2, delta_tuning, w_dec, label=r'$\Delta_{\mathrm{tuning}}$ (Vanilla $\rightarrow$ MLP-TD)',
             color='#4daf4a', alpha=0.85, edgecolor='black', linewidth=0.8)
b2 = ax3.bar(x_all + w_dec/2, delta_arch, w_dec, label=r'$\Delta_{\mathrm{arch}}$ (MLP-TD $\rightarrow$ RealMLP-TD)',
             color='#e41a1c', alpha=0.85, edgecolor='black', linewidth=0.8)

ax3.axhline(0, color='black', linewidth=0.8, linestyle='--')
ax3.set_title('Ablation Gains (Positive = Error Reduction)', fontsize=13, fontweight='bold', pad=12)
ax3.set_xticks(x_all)
ax3.set_xticklabels([d.replace('_', '\n').capitalize() for d in datasets_all], fontsize=10, fontweight='semibold')
ax3.set_ylabel('Score Improvement', fontsize=11)
ax3.legend(frameon=True, facecolor='white', framealpha=0.9, fontsize=9.5)

plt.suptitle("NeurIPS 2024 Controlled Ablation: Isolating Tuning vs Architecture on Tabular Data", fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('ablation_results.png', dpi=300, bbox_inches='tight')
print("Successfully generated 'ablation_results.png'.")

