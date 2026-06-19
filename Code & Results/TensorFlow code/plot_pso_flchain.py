"""
Plot_PSO_CICIDS_FLchain.py
用 PSO + CIC-IDS2017 聯邦學習結果，結合 FLchain 區塊鏈延遲模擬
產生「時間軸上的準確率」圖
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # 不需要 GUI
import matplotlib.pyplot as plt
import os

# =====================================================================
#  STEP 1: 設定區塊鏈網路參數
# =====================================================================

users = [50, 100]
partitions = [0.1, 0.25, 0.5, 0.75, 1.0]

mu = 2.5             # 出塊速率 (blocks/sec)
M = 10               # 礦工數量
S_h = 200e3          # 區塊頭大小 (bits)
S_t = 8 * 0.343e6    # FNN 模型大小 (bits) ≈ 0.343 MB
sigma = 0.1e-4       # 計算時間 (sec/sample)
R_node = 1           # 上行頻寬 (Mbps)
R_p2p = 5            # P2P 頻寬 (Mbps)
avg_local_data = 100
num_rounds = 200
upper_bound_accuracy = 0.97

# =====================================================================
#  STEP 2: 計算區塊鏈延遲
# =====================================================================

block_size = np.ceil(np.outer(partitions, users)).astype(int)

# 計算最佳交易到達率 λ
lam = np.zeros((len(partitions), len(users)))
for k in range(len(users)):
    for i in range(len(partitions)):
        lam[i, k] = np.sqrt(users[k] / (
            (S_h + S_t * block_size[i, k]) / (R_node * 1e6) +
            avg_local_data * sigma +
            S_t / (R_node * 1e6)
        ))
lam = np.round(lam, 1)

# 計算每種配置的延遲
# 注意: T_bp 是基於 block_size (不是全部 K 個用戶)
# 這是非同步模式的計算方式，Υ=1 時 block_size=K
T_iter = np.zeros((len(partitions), len(users)))
for i in range(len(users)):
    for j in range(len(partitions)):
        bs = block_size[j, i]
        l = lam[j, i]

        # 區塊傳播時間（只包含 bs 個模型更新）
        T_bp = (S_h + S_t * bs) / (R_p2p * 1e6)

        # 分叉機率
        p_fork = 1 - np.exp(-mu * (M - 1) * T_bp)

        # 如果分叉機率接近 1，限制它（避免 inf）
        p_fork = min(p_fork, 0.99)

        # 排隊延遲近似
        queue_delay = bs / (2 * l) + 1/mu if l > 0 else 1/mu

        # 迭代時間
        T_iter[j, i] = (queue_delay + T_bp) / (1 - p_fork)

print("=" * 60)
print("FLchain 區塊鏈延遲模擬結果")
print("=" * 60)
print(f"\nModel size: {S_t/8/1e6:.3f} MB")
print(f"Miners: {M}, Mining rate: {mu} blocks/sec")
print(f"R_p2p: {R_p2p} Mbps, R_node: {R_node} Mbps\n")

print("Block size (transactions per block):")
for i, p in enumerate(partitions):
    for j, u in enumerate(users):
        print(f"  K={u}, Y={p:.0%}: bs={block_size[i,j]}", end="")
    print()

print("\nFL round time (seconds):")
labels_list = []
for j, p in enumerate(partitions):
    if p < 1:
        lbl = f"a-FLchain (Y={p:.0%})"
    else:
        lbl = "s-FLchain (Y=100%)"
    labels_list.append(lbl)
    print(f"  {lbl:>25}", end="")
    for i in range(len(users)):
        print(f"  K={users[i]}: {T_iter[j,i]:>7.2f}s", end="")
    print()

# =====================================================================
#  STEP 3: 讀取 PSO accuracy 結果
# =====================================================================

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

root_iid = os.path.join(project_root, 'OUTPUTS', 'output_tensorflow',
                        'results_cicids_pso', 'num_classes_15_fnn')
root_noniid = os.path.join(project_root, 'OUTPUTS', 'output_tensorflow',
                           'results_cicids_pso', 'num_classes_3_fnn')

def read_accuracy_file(filepath, n_rounds=200):
    if not os.path.exists(filepath):
        print(f"  [WARNING] Not found: {os.path.basename(filepath)}")
        return None
    data = np.loadtxt(filepath).flatten()
    return data[:n_rounds]

# 確認檔名格式 (Υ=1 的檔名是 _1 而非 _1.0)
def format_partition(p):
    """將 partition 值轉為檔名中的格式"""
    if p == int(p):
        return str(int(p))
    else:
        return str(p)

# 驗證
test_file = os.path.join(root_iid, f'PSO_eval_accuracy_K{users[0]}_{format_partition(partitions[0])}.txt')
print(f"\nTest file: {test_file}")
print(f"  Exists: {os.path.exists(test_file)}")

# =====================================================================
#  STEP 4: 繪圖
# =====================================================================

iteration_time = T_iter.T  # shape: (len(users), len(partitions))

colors = ['#e74c3c', '#e67e22', '#2ecc71', '#3498db', '#9b59b6']
labels = ['a-FLchain (10%)', 'a-FLchain (25%)', 'a-FLchain (50%)',
          'a-FLchain (75%)', 's-FLchain (100%)']

output_dir = os.path.join(project_root, 'OUTPUTS', 'figures_flchain')
os.makedirs(output_dir, exist_ok=True)

# --- Figure 1: Delay bar chart ---
fig1, ax1 = plt.subplots(figsize=(10, 6))
x = np.arange(len(users))
width = 0.15
for j in range(len(partitions)):
    ax1.bar(x + j * width - 2*width, T_iter[j], width,
            label=labels[j], color=colors[j], edgecolor='white')
ax1.set_xlabel('Number of users, K', fontsize=14)
ax1.set_ylabel('FL round time (seconds)', fontsize=14)
ax1.set_title('FLchain Round Delay (PSO + CIC-IDS2017 FNN)', fontsize=15)
ax1.set_xticks(x)
ax1.set_xticklabels([str(u) for u in users], fontsize=13)
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3, axis='y')
ax1.tick_params(labelsize=12)
plt.tight_layout()
fig1_path = os.path.join(output_dir, 'FLchain_delay_bar.png')
plt.savefig(fig1_path, dpi=150, bbox_inches='tight')
print(f"\n[SAVED] {fig1_path}")

# --- Figure 2: IID accuracy vs time ---
fig2, axes2 = plt.subplots(1, len(users), figsize=(14, 5), sharey=True)
if len(users) == 1:
    axes2 = [axes2]
fig2.suptitle('PSO + CIC-IDS2017 FLchain: Accuracy vs Time (IID)', fontsize=16, y=1.02)

has_data = False
for k in range(len(users)):
    ax = axes2[k]
    for p_idx in range(len(partitions)):
        p_str = format_partition(partitions[p_idx])
        fname = f'PSO_eval_accuracy_K{users[k]}_{p_str}.txt'
        fpath = os.path.join(root_iid, fname)
        acc = read_accuracy_file(fpath, num_rounds)

        if acc is not None:
            has_data = True
            time_axis = np.arange(1, num_rounds + 1) * iteration_time[k, p_idx]
            ax.plot(time_axis, acc, linewidth=2, color=colors[p_idx],
                    label=labels[p_idx], alpha=0.9)

    # Centralized upper bound
    max_t = np.max(iteration_time[k])
    max_time = np.arange(1, num_rounds + 1) * max_t
    ax.plot(max_time, upper_bound_accuracy * np.ones(num_rounds),
            'k--', linewidth=2, label='Centralized', alpha=0.7)

    ax.set_title(f'K = {users[k]}', fontsize=14)
    ax.set_xlabel('Time (s)', fontsize=12)
    if k == 0:
        ax.set_ylabel('Eval Accuracy', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=11)
    ax.set_ylim([0.5, 1.0])
    if k == len(users) - 1:
        ax.legend(fontsize=9, loc='lower right')

plt.tight_layout()
fig2_path = os.path.join(output_dir, 'FLchain_accuracy_IID.png')
plt.savefig(fig2_path, dpi=150, bbox_inches='tight')
print(f"[SAVED] {fig2_path}")

# --- Figure 3: Non-IID accuracy vs time ---
fig3, axes3 = plt.subplots(1, len(users), figsize=(14, 5), sharey=True)
if len(users) == 1:
    axes3 = [axes3]
fig3.suptitle('PSO + CIC-IDS2017 FLchain: Accuracy vs Time (Non-IID)', fontsize=16, y=1.02)

for k in range(len(users)):
    ax = axes3[k]
    for p_idx in range(len(partitions)):
        p_str = format_partition(partitions[p_idx])
        fname = f'PSO_eval_accuracy_K{users[k]}_{p_str}.txt'
        fpath = os.path.join(root_noniid, fname)
        acc = read_accuracy_file(fpath, num_rounds)

        if acc is not None:
            time_axis = np.arange(1, num_rounds + 1) * iteration_time[k, p_idx]
            ax.plot(time_axis, acc, linewidth=2, color=colors[p_idx],
                    label=labels[p_idx], alpha=0.9)

    max_t = np.max(iteration_time[k])
    max_time = np.arange(1, num_rounds + 1) * max_t
    ax.plot(max_time, upper_bound_accuracy * np.ones(num_rounds),
            'k--', linewidth=2, label='Centralized', alpha=0.7)

    ax.set_title(f'K = {users[k]}', fontsize=14)
    ax.set_xlabel('Time (s)', fontsize=12)
    if k == 0:
        ax.set_ylabel('Eval Accuracy', fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=11)
    ax.set_ylim([0.5, 1.0])
    if k == len(users) - 1:
        ax.legend(fontsize=9, loc='lower right')

plt.tight_layout()
fig3_path = os.path.join(output_dir, 'FLchain_accuracy_NonIID.png')
plt.savefig(fig3_path, dpi=150, bbox_inches='tight')
print(f"[SAVED] {fig3_path}")

print(f"\nAll figures saved to: {output_dir}")
