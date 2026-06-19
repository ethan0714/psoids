#!/usr/bin/env python3
"""
PSO vs Random 全面對比分析腳本
比較: Random IID, Random Non-IID, PSO IID, PSO Non-IID
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# =====================================================================
# 參數設定
# =====================================================================
users = [50, 100]
partitions = [0.1, 0.25, 0.5, 0.75, 1]
num_rounds = 200
last_n = 50  # 取最後 50 輪計算平均

# 路徑
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.normpath(os.path.join(script_dir, '..', '..', '..'))

paths = {
    'Random IID':     os.path.join(project_root, 'OUTPUTS/output_tensorflow/results_cicids/num_classes_15_fnn'),
    'Random Non-IID': os.path.join(project_root, 'OUTPUTS/output_tensorflow/results_cicids/num_classes_3_fnn'),
    'PSO IID':        os.path.join(project_root, 'OUTPUTS/output_tensorflow/results_cicids_pso/num_classes_15_fnn'),
    'PSO Non-IID':    os.path.join(project_root, 'OUTPUTS/output_tensorflow/results_cicids_pso/num_classes_3_fnn'),
}

prefixes = {
    'Random IID': '', 'Random Non-IID': '',
    'PSO IID': 'PSO_', 'PSO Non-IID': 'PSO_',
}

output_dir = os.path.join(script_dir, 'comparison_figures')
os.makedirs(output_dir, exist_ok=True)

def fmt_p(p):
    return str(int(p)) if p == int(p) else str(p)

def load(path):
    if not os.path.exists(path):
        return None
    try:
        return np.loadtxt(path).flatten()
    except:
        return None

# =====================================================================
# 1. 收集所有資料
# =====================================================================
print("=" * 70)
print("PSO vs Random 全面對比分析")
print("=" * 70)

# data[method][K][partition_idx] = accuracy array
data = {}
for method in paths:
    data[method] = {}
    for k in users:
        data[method][k] = {}
        for p_idx, p in enumerate(partitions):
            prefix = prefixes[method]
            fname = f'{prefix}eval_accuracy_K{k}_{fmt_p(p)}.txt'
            fpath = os.path.join(paths[method], fname)
            acc = load(fpath)
            data[method][k][p_idx] = acc
            if acc is None:
                print(f"  [SKIP] {method} K={k} C={p}: file not found")

# =====================================================================
# 2. 計算統計數據
# =====================================================================
print("\n" + "=" * 70)
print("統計數據: 最後 50 輪平均 Eval Accuracy")
print("=" * 70)

stats = {}  # stats[method][K][p_idx] = (mean, std, max)
for method in paths:
    stats[method] = {}
    for k in users:
        stats[method][k] = {}
        for p_idx, p in enumerate(partitions):
            acc = data[method][k][p_idx]
            if acc is not None and len(acc) >= num_rounds:
                last = acc[num_rounds - last_n:num_rounds]
                stats[method][k][p_idx] = {
                    'mean': np.mean(last),
                    'std': np.std(last),
                    'max': np.max(last),
                    'final': acc[num_rounds - 1],
                    'round_90': next((i for i, v in enumerate(acc) if v >= 0.90), num_rounds),
                }
            else:
                stats[method][k][p_idx] = None

# Print table
for k in users:
    print(f"\n--- K = {k} ---")
    header = f"{'Method':<18} {'C':>6}"
    header += f"  {'Mean':>7} {'Std':>7} {'Max':>7} {'Final':>7} {'R@90%':>6}"
    print(header)
    print("-" * len(header))
    for method in ['Random IID', 'PSO IID', 'Random Non-IID', 'PSO Non-IID']:
        for p_idx, p in enumerate(partitions):
            s = stats[method][k][p_idx]
            if s:
                print(f"{method:<18} {p:>5.0%}  {s['mean']:>7.4f} {s['std']:>7.4f} "
                      f"{s['max']:>7.4f} {s['final']:>7.4f} {s['round_90']:>6d}")
            else:
                print(f"{method:<18} {p:>5.0%}  {'N/A':>7} {'N/A':>7} {'N/A':>7} {'N/A':>7} {'N/A':>6}")

# =====================================================================
# 3. 輸出 CSV 表格
# =====================================================================
csv_path = os.path.join(output_dir, 'comparison_table.csv')
with open(csv_path, 'w') as f:
    f.write("Method,K,C,Mean_Acc,Std,Max_Acc,Final_Acc,Round_to_90%\n")
    for method in ['Random IID', 'PSO IID', 'Random Non-IID', 'PSO Non-IID']:
        for k in users:
            for p_idx, p in enumerate(partitions):
                s = stats[method][k][p_idx]
                if s:
                    f.write(f"{method},{k},{p},{s['mean']:.4f},{s['std']:.4f},"
                            f"{s['max']:.4f},{s['final']:.4f},{s['round_90']}\n")
print(f"\n[SAVED] {csv_path}")

# =====================================================================
# 4. 繪製對比圖
# =====================================================================

colors_method = {
    'Random IID': '#3498db',
    'PSO IID': '#e74c3c',
    'Random Non-IID': '#2ecc71',
    'PSO Non-IID': '#e67e22',
}

# --- Figure 1: 4-way accuracy curves for each (K, C) ---
for k in users:
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f'Accuracy Comparison: K={k} Clients', fontsize=18, y=1.01)

    for p_idx, p in enumerate(partitions):
        row = p_idx // 3
        col = p_idx % 3
        ax = axes[row][col]

        for method in ['Random IID', 'PSO IID', 'Random Non-IID', 'PSO Non-IID']:
            acc = data[method][k][p_idx]
            if acc is not None:
                ls = '-' if 'PSO' in method else '--'
                lw = 2.5 if 'PSO' in method else 1.5
                alpha = 1.0 if 'PSO' in method else 0.6
                ax.plot(np.arange(1, min(len(acc), num_rounds) + 1), acc[:num_rounds],
                        linewidth=lw, linestyle=ls, color=colors_method[method],
                        label=method, alpha=alpha)

        ax.set_title(f'C = {p:.0%}', fontsize=14)
        ax.set_xlabel('Rounds', fontsize=11)
        ax.set_ylabel('Eval Accuracy', fontsize=11)
        ax.set_ylim([0.5, 1.0])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc='lower right')

    # Hide last subplot if odd number
    if len(partitions) < 6:
        axes[1][2].axis('off')

    plt.tight_layout()
    save_path = os.path.join(output_dir, f'comparison_curves_K{k}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[SAVED] {save_path}")

# --- Figure 2: Mean accuracy bar chart (4 methods side by side) ---
fig, axes = plt.subplots(1, len(users), figsize=(16, 6))
if len(users) == 1:
    axes = [axes]

methods_order = ['Random IID', 'PSO IID', 'Random Non-IID', 'PSO Non-IID']
bar_colors = [colors_method[m] for m in methods_order]

for k_idx, k in enumerate(users):
    ax = axes[k_idx]
    x = np.arange(len(partitions))
    width = 0.2

    for m_idx, method in enumerate(methods_order):
        means = []
        stds = []
        for p_idx in range(len(partitions)):
            s = stats[method][k][p_idx]
            if s:
                means.append(s['mean'])
                stds.append(s['std'])
            else:
                means.append(0)
                stds.append(0)

        offset = (m_idx - 1.5) * width
        ax.bar(x + offset, means, width, label=method,
               color=bar_colors[m_idx], yerr=stds, capsize=3, alpha=0.85)

    ax.set_xlabel('Participation Rate (C)', fontsize=13)
    ax.set_ylabel('Mean Eval Accuracy (Last 50 Rounds)', fontsize=12)
    ax.set_title(f'K = {k} Clients', fontsize=15)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{p:.0%}' for p in partitions], fontsize=12)
    ax.set_ylim([0.7, 1.0])
    ax.legend(fontsize=10, loc='lower right')
    ax.grid(True, alpha=0.3, axis='y')

fig.suptitle('Mean Accuracy: Random vs PSO, IID vs Non-IID', fontsize=17, y=1.02)
plt.tight_layout()
save_path = os.path.join(output_dir, 'comparison_bar_chart.png')
plt.savefig(save_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {save_path}")

# --- Figure 3: PSO improvement (delta accuracy) ---
fig, axes = plt.subplots(1, len(users), figsize=(14, 5))
if len(users) == 1:
    axes = [axes]

for k_idx, k in enumerate(users):
    ax = axes[k_idx]
    x = np.arange(len(partitions))

    delta_iid = []
    delta_noniid = []
    for p_idx in range(len(partitions)):
        s_ri = stats['Random IID'][k][p_idx]
        s_pi = stats['PSO IID'][k][p_idx]
        s_rn = stats['Random Non-IID'][k][p_idx]
        s_pn = stats['PSO Non-IID'][k][p_idx]

        d_iid = (s_pi['mean'] - s_ri['mean']) * 100 if (s_ri and s_pi) else 0
        d_noniid = (s_pn['mean'] - s_rn['mean']) * 100 if (s_rn and s_pn) else 0
        delta_iid.append(d_iid)
        delta_noniid.append(d_noniid)

    width = 0.35
    bars1 = ax.bar(x - width/2, delta_iid, width, label='IID improvement',
                   color='#3498db', alpha=0.85)
    bars2 = ax.bar(x + width/2, delta_noniid, width, label='Non-IID improvement',
                   color='#e67e22', alpha=0.85)

    # Add value labels
    for bar in bars1:
        h = bar.get_height()
        ax.annotate(f'{h:+.2f}%', xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax.annotate(f'{h:+.2f}%', xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    ax.axhline(y=0, color='black', linewidth=0.8)
    ax.set_xlabel('Participation Rate (C)', fontsize=13)
    ax.set_ylabel('Accuracy Improvement (%)', fontsize=12)
    ax.set_title(f'K = {k} Clients', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{p:.0%}' for p in partitions], fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

fig.suptitle('PSO Improvement over Random Selection', fontsize=16, y=1.02)
plt.tight_layout()
save_path = os.path.join(output_dir, 'pso_improvement_delta.png')
plt.savefig(save_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {save_path}")

# --- Figure 4: Rounds to 90% accuracy ---
fig, axes = plt.subplots(1, len(users), figsize=(14, 5))
if len(users) == 1:
    axes = [axes]

for k_idx, k in enumerate(users):
    ax = axes[k_idx]
    x = np.arange(len(partitions))

    for m_idx, method in enumerate(methods_order):
        rounds_90 = []
        for p_idx in range(len(partitions)):
            s = stats[method][k][p_idx]
            rounds_90.append(s['round_90'] if s else num_rounds)

        offset = (m_idx - 1.5) * 0.2
        ax.bar(x + offset, rounds_90, 0.2, label=method,
               color=bar_colors[m_idx], alpha=0.85)

    ax.set_xlabel('Participation Rate (C)', fontsize=13)
    ax.set_ylabel('Rounds to reach 90% accuracy', fontsize=12)
    ax.set_title(f'K = {k} Clients', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([f'{p:.0%}' for p in partitions], fontsize=12)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')

fig.suptitle('Convergence Speed: Rounds to reach 90% Accuracy', fontsize=16, y=1.02)
plt.tight_layout()
save_path = os.path.join(output_dir, 'rounds_to_90pct.png')
plt.savefig(save_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"[SAVED] {save_path}")

print(f"\nAll figures saved to: {output_dir}")
