#!/usr/bin/env python3
"""
CIC-IDS2017 Federated Learning Results Plotting Script
繪製 CIC-IDS2017 聯邦學習訓練結果圖表
"""

import numpy as np
import matplotlib.pyplot as plt
import os

# 參數設定
users = [50, 100]  # K=50 和 K=100
partitions = [0.1, 0.25, 0.5, 0.75, 1]  # 所有參與率
num_rounds = 200  # 正式訓練 200 輪

# 設定資料夾路徑
script_dir = os.path.dirname(os.path.abspath(__file__))
root_folder = os.path.join(script_dir, '../../..', 'OUTPUTS/output_tensorflow/results_cicids/num_classes_3_fnn')
root_folder = os.path.normpath(root_folder)

# 輸出資料夾
output_dir = os.path.join(script_dir, 'figures_non_iid')
os.makedirs(output_dir, exist_ok=True)

# 圖表樣式設定
line_styles = ['-', '--', ':', '-.', '-']
legend_labels = ['C=10%', 'C=25%', 'C=50%', 'C=75%', 'C=100%']
colors = plt.cm.tab10(np.linspace(0, 1, 10))

plt.rcParams['font.size'] = 12
plt.rcParams['figure.figsize'] = (14, 5)


def load_data(file_path):
    """讀取 txt 檔案中的資料"""
    try:
        data = np.loadtxt(file_path)
        return data.flatten()
    except Exception as e:
        print(f"警告: 無法讀取 {file_path}: {e}")
        return None


def plot_metric(metric_name, file_prefix, ylabel, title, ylim=None):
    """繪製指定指標的圖表"""
    fig, axes = plt.subplots(1, len(users), figsize=(14, 5))
    if len(users) == 1:
        axes = [axes]
    
    results_all = {}
    
    for k_idx, k in enumerate(users):
        ax = axes[k_idx]
        results_all[k] = []
        
        for p_idx, p in enumerate(partitions):
            # 處理檔案名稱格式 (1.0 -> 1, 0.5 -> 0.5)
            p_str = str(int(p)) if p == int(p) else str(p)
            file_path = os.path.join(root_folder, f'{file_prefix}_K{k}_{p_str}.txt')
            data = load_data(file_path)
            
            if data is not None:
                rounds = np.arange(1, len(data) + 1)
                ax.plot(rounds, data, linewidth=2.0, 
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
    
    fig.suptitle(f'CIC-IDS2017 Federated Learning - {title}', fontsize=16)
    plt.tight_layout()
    
    # 儲存圖片
    save_path = os.path.join(output_dir, f'cicids_{metric_name}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"已儲存: {save_path}")
    
    return results_all


def plot_bar_chart(results_eval_acc):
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
    
    # 繪製長條圖
    x = np.arange(len(users))
    width = 0.15
    
    for p_idx in range(len(partitions)):
        offset = (p_idx - len(partitions)/2 + 0.5) * width
        bars = ax.bar(x + offset, mean_acc[:, p_idx], width, 
                     label=legend_labels[p_idx], color=colors[p_idx],
                     yerr=std_acc[:, p_idx], capsize=3)
    
    ax.set_xlabel('Number of Clients, K', fontsize=12)
    ax.set_ylabel('Mean Eval Accuracy (Last 50 Rounds)', fontsize=12)
    ax.set_title('CIC-IDS2017: Mean Accuracy Comparison', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(users)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'cicids_mean_accuracy_bar.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"已儲存: {save_path}")


def main():
    print("=" * 50)
    print("CIC-IDS2017 聯邦學習結果繪圖")
    print("=" * 50)
    print(f"資料來源: {root_folder}")
    print(f"客戶端數量 K: {users}")
    print(f"參與率 C: {partitions}")
    print(f"訓練輪數: {num_rounds}")
    print("=" * 50)
    
    # 1. Eval Accuracy
    print("\n[1/6] 繪製 Eval Accuracy...")
    results_eval = plot_metric('eval_accuracy', 'eval_accuracy', 
                               'Eval Accuracy', 'Evaluation Accuracy', ylim=[0, 1])
    
    # 2. Test Accuracy
    print("[2/6] 繪製 Test Accuracy...")
    plot_metric('test_accuracy', 'test_accuracy', 
                'Test Accuracy', 'Test Accuracy', ylim=[0, 1])
    
    # 3. Train Loss
    print("[3/6] 繪製 Train Loss...")
    plot_metric('train_loss', 'train_loss', 
                'Train Loss', 'Training Loss')
    
    # 4. Eval Loss
    print("[4/6] 繪製 Eval Loss...")
    plot_metric('eval_loss', 'eval_loss', 
                'Eval Loss', 'Evaluation Loss')
    
    # 5. Iteration Time
    print("[5/6] 繪製 Iteration Time...")
    plot_metric('iteration_time', 'iteration_time', 
                'Iteration Time (s)', 'Iteration Time per Round')
    
    # 6. Bar Chart
    print("[6/6] 繪製平均準確率長條圖...")
    plot_bar_chart(results_eval)
    
    print("\n" + "=" * 50)
    print("繪圖完成!")
    print(f"圖片已儲存至: {output_dir}")
    print("=" * 50)


if __name__ == "__main__":
    main()
