#!/usr/bin/env python3
"""
CIC-IDS2017 PSO Federated Learning Results Plotting Script
繪製 CIC-IDS2017 PSO 客戶端選擇的聯邦學習訓練結果圖表

資料來源: results_cicids_pso/ (PSO 版本)
對比原始: results_cicids/ (隨機選擇版本)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

# 參數設定
users = [50, 100]  # K=50 和 K=100
partitions = [0.1, 0.25, 0.5, 0.75, 1]  # 所有參與率
num_rounds = 200  # 正式訓練 200 輪

# 設定資料夾路徑（PSO 版本）
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.normpath(os.path.join(script_dir, '..', '..', '..'))

# PSO 結果路徑
root_folder_iid = os.path.join(project_root, 'OUTPUTS', 'output_tensorflow',
                                'results_cicids_pso', 'num_classes_15_fnn')
root_folder_noniid = os.path.join(project_root, 'OUTPUTS', 'output_tensorflow',
                                   'results_cicids_pso', 'num_classes_3_fnn')

# 原始隨機選擇結果路徑（用於對比）
root_folder_random_iid = os.path.join(project_root, 'OUTPUTS', 'output_tensorflow',
                                       'results_cicids', 'num_classes_15_fnn')
root_folder_random_noniid = os.path.join(project_root, 'OUTPUTS', 'output_tensorflow',
                                          'results_cicids', 'num_classes_3_fnn')

# 圖表樣式設定
line_styles = ['-', '--', ':', '-.', '-']
legend_labels = ['C=10%', 'C=25%', 'C=50%', 'C=75%', 'C=100%']
colors = plt.cm.tab10(np.linspace(0, 1, 10))

plt.rcParams['font.size'] = 12
plt.rcParams['figure.figsize'] = (14, 5)


def format_partition(p):
    """將 partition 值轉為檔名中的格式 (1.0 -> 1, 0.5 -> 0.5)"""
    if p == int(p):
        return str(int(p))
    else:
        return str(p)


def load_data(file_path):
    """讀取 txt 檔案中的資料"""
    try:
        data = np.loadtxt(file_path)
        return data.flatten()
    except Exception as e:
        print(f"  警告: 無法讀取 {os.path.basename(file_path)}: {e}")
        return None


def plot_metric(metric_name, file_prefix, ylabel, title, root_folder, output_dir, ylim=None):
    """繪製指定指標的圖表（PSO 版本）"""
    fig, axes = plt.subplots(1, len(users), figsize=(14, 5))
    if len(users) == 1:
        axes = [axes]

    results_all = {}

    for k_idx, k in enumerate(users):
        ax = axes[k_idx]
        results_all[k] = []

        for p_idx, p in enumerate(partitions):
            p_str = format_partition(p)
            file_path = os.path.join(root_folder, f'{file_prefix}_K{k}_{p_str}.txt')
            data = load_data(file_path)

            if data is not None:
                rounds = np.arange(1, min(len(data), num_rounds) + 1)
                plot_data = data[:num_rounds]
                ax.plot(rounds, plot_data, linewidth=2.0,
                       linestyle=line_styles[p_idx],
                       color=colors[p_idx],
                       label=legend_labels[p_idx])
                results_all[k].append(data)

        ax.grid(True, alpha=0.3)
        ax.set_title(f'K = {k} Clients', fontsize=14)
        ax.set_xlabel('Communication Rounds', fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        if ylim:
            ax.set_ylim(ylim)
        ax.legend(loc='best')

    fig.suptitle(f'CIC-IDS2017 PSO FL - {title}', fontsize=16)
    plt.tight_layout()

    save_path = os.path.join(output_dir, f'pso_cicids_{metric_name}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已儲存: {save_path}")

    return results_all


def plot_bar_chart(results_eval_acc, output_dir, tag=''):
    """繪製最後 50 輪平均準確率長條圖"""
    fig, ax = plt.subplots(figsize=(10, 6))

    last_rounds = 50
    start_round = num_rounds - last_rounds

    mean_acc = np.zeros((len(users), len(partitions)))
    std_acc = np.zeros((len(users), len(partitions)))

    for k_idx, k in enumerate(users):
        if k in results_eval_acc:
            for p_idx, data in enumerate(results_eval_acc[k]):
                if data is not None and len(data) >= num_rounds:
                    mean_acc[k_idx, p_idx] = np.mean(data[start_round:num_rounds])
                    std_acc[k_idx, p_idx] = np.std(data[start_round:num_rounds])

    x = np.arange(len(users))
    width = 0.15

    for p_idx in range(len(partitions)):
        offset = (p_idx - len(partitions)/2 + 0.5) * width
        ax.bar(x + offset, mean_acc[:, p_idx], width,
               label=legend_labels[p_idx], color=colors[p_idx],
               yerr=std_acc[:, p_idx], capsize=3)

    ax.set_xlabel('Number of Clients, K', fontsize=12)
    ax.set_ylabel('Mean Eval Accuracy (Last 50 Rounds)', fontsize=12)
    ax.set_title(f'CIC-IDS2017 PSO: Mean Accuracy Comparison {tag}', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(users)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1])

    plt.tight_layout()
    save_path = os.path.join(output_dir, f'pso_cicids_mean_accuracy_bar{tag}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已儲存: {save_path}")


def plot_pso_vs_random(root_pso, root_random, output_dir, data_type='IID'):
    """繪製 PSO vs Random 選擇的對比圖"""
    fig, axes = plt.subplots(1, len(users), figsize=(14, 5))
    if len(users) == 1:
        axes = [axes]

    for k_idx, k in enumerate(users):
        ax = axes[k_idx]

        for p_idx, p in enumerate(partitions):
            p_str = format_partition(p)

            # PSO 結果
            pso_path = os.path.join(root_pso, f'PSO_eval_accuracy_K{k}_{p_str}.txt')
            pso_data = load_data(pso_path)

            # Random 結果
            random_path = os.path.join(root_random, f'eval_accuracy_K{k}_{p_str}.txt')
            random_data = load_data(random_path)

            if pso_data is not None:
                rounds = np.arange(1, min(len(pso_data), num_rounds) + 1)
                ax.plot(rounds, pso_data[:num_rounds], linewidth=2.0,
                       color=colors[p_idx], linestyle='-',
                       label=f'PSO C={p:.0%}')

            if random_data is not None:
                rounds = np.arange(1, min(len(random_data), num_rounds) + 1)
                ax.plot(rounds, random_data[:num_rounds], linewidth=1.5,
                       color=colors[p_idx], linestyle='--', alpha=0.6,
                       label=f'Random C={p:.0%}')

        ax.grid(True, alpha=0.3)
        ax.set_title(f'K = {k} Clients ({data_type})', fontsize=14)
        ax.set_xlabel('Communication Rounds', fontsize=12)
        ax.set_ylabel('Eval Accuracy', fontsize=12)
        ax.set_ylim([0, 1.0])
        ax.legend(fontsize=8, loc='lower right', ncol=2)

    fig.suptitle(f'CIC-IDS2017: PSO vs Random Client Selection ({data_type})', fontsize=16)
    plt.tight_layout()

    save_path = os.path.join(output_dir, f'pso_vs_random_{data_type}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  已儲存: {save_path}")


def main():
    print("=" * 60)
    print("CIC-IDS2017 PSO 聯邦學習結果繪圖")
    print("=" * 60)
    print(f"PSO IID 資料:     {root_folder_iid}")
    print(f"PSO Non-IID 資料: {root_folder_noniid}")
    print(f"客戶端數量 K: {users}")
    print(f"參與率 C: {partitions}")
    print(f"訓練輪數: {num_rounds}")
    print("=" * 60)

    # ============================================================
    # Part 1: IID 結果 (num_classes=15)
    # ============================================================
    output_iid = os.path.join(script_dir, 'figures')
    os.makedirs(output_iid, exist_ok=True)

    print("\n--- IID 結果 (num_classes=15) ---")

    print("\n[1/6] 繪製 PSO Eval Accuracy (IID)...")
    results_eval_iid = plot_metric('eval_accuracy_iid', 'PSO_eval_accuracy',
                                    'Eval Accuracy', 'Evaluation Accuracy (IID)',
                                    root_folder_iid, output_iid, ylim=[0, 1])

    print("[2/6] 繪製 PSO Test Accuracy (IID)...")
    plot_metric('test_accuracy_iid', 'PSO_test_accuracy',
                'Test Accuracy', 'Test Accuracy (IID)',
                root_folder_iid, output_iid, ylim=[0, 1])

    print("[3/6] 繪製 PSO Train Loss (IID)...")
    plot_metric('train_loss_iid', 'PSO_train_loss',
                'Train Loss', 'Training Loss (IID)',
                root_folder_iid, output_iid)

    print("[4/6] 繪製 PSO Eval Loss (IID)...")
    plot_metric('eval_loss_iid', 'PSO_eval_loss',
                'Eval Loss', 'Evaluation Loss (IID)',
                root_folder_iid, output_iid)

    print("[5/6] 繪製 PSO Iteration Time (IID)...")
    plot_metric('iteration_time_iid', 'PSO_iteration_time',
                'Iteration Time (s)', 'Iteration Time per Round (IID)',
                root_folder_iid, output_iid)

    print("[6/6] 繪製平均準確率長條圖 (IID)...")
    plot_bar_chart(results_eval_iid, output_iid, tag='_iid')

    # ============================================================
    # Part 2: Non-IID 結果 (num_classes=3)
    # ============================================================
    output_noniid = os.path.join(script_dir, 'figures_non_iid')
    os.makedirs(output_noniid, exist_ok=True)

    print("\n--- Non-IID 結果 (num_classes=3) ---")

    print("\n[1/6] 繪製 PSO Eval Accuracy (Non-IID)...")
    results_eval_noniid = plot_metric('eval_accuracy_noniid', 'PSO_eval_accuracy',
                                       'Eval Accuracy', 'Evaluation Accuracy (Non-IID)',
                                       root_folder_noniid, output_noniid, ylim=[0, 1])

    print("[2/6] 繪製 PSO Test Accuracy (Non-IID)...")
    plot_metric('test_accuracy_noniid', 'PSO_test_accuracy',
                'Test Accuracy', 'Test Accuracy (Non-IID)',
                root_folder_noniid, output_noniid, ylim=[0, 1])

    print("[3/6] 繪製 PSO Train Loss (Non-IID)...")
    plot_metric('train_loss_noniid', 'PSO_train_loss',
                'Train Loss', 'Training Loss (Non-IID)',
                root_folder_noniid, output_noniid)

    print("[4/6] 繪製 PSO Eval Loss (Non-IID)...")
    plot_metric('eval_loss_noniid', 'PSO_eval_loss',
                'Eval Loss', 'Evaluation Loss (Non-IID)',
                root_folder_noniid, output_noniid)

    print("[5/6] 繪製 PSO Iteration Time (Non-IID)...")
    plot_metric('iteration_time_noniid', 'PSO_iteration_time',
                'Iteration Time (s)', 'Iteration Time per Round (Non-IID)',
                root_folder_noniid, output_noniid)

    print("[6/6] 繪製平均準確率長條圖 (Non-IID)...")
    plot_bar_chart(results_eval_noniid, output_noniid, tag='_noniid')

    # ============================================================
    # Part 3: PSO vs Random 對比圖
    # ============================================================
    print("\n--- PSO vs Random 對比 ---")

    if os.path.isdir(root_folder_random_iid):
        print("\n[Bonus] 繪製 PSO vs Random (IID)...")
        plot_pso_vs_random(root_folder_iid, root_folder_random_iid, output_iid, 'IID')

    if os.path.isdir(root_folder_random_noniid):
        print("[Bonus] 繪製 PSO vs Random (Non-IID)...")
        plot_pso_vs_random(root_folder_noniid, root_folder_random_noniid, output_noniid, 'Non-IID')

    print("\n" + "=" * 60)
    print("繪圖完成!")
    print(f"IID 圖片:     {output_iid}")
    print(f"Non-IID 圖片: {output_noniid}")
    print("=" * 60)


if __name__ == "__main__":
    main()
