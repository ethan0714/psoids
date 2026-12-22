import collections
import numpy as np
import pandas as pd
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # 0=全部,1=INFO,2=WARNING,3=ERROR
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
import tensorflow_federated as tff
import random
import time
from datetime import datetime
import matplotlib
matplotlib.use('Agg')  # 非互動式後端，適合伺服器環境
import matplotlib.pyplot as plt
import nest_asyncio
from monitor import TrainingMonitor

nest_asyncio.apply()
np.random.seed(1000)

tf.compat.v1.enable_v2_behavior()
tf.compat.v1.graph_util.extract_sub_graph

# ============================================================
# 0. PARAMETERS
# ============================================================

SELECTED_MODEL = 'First FNN'  # 1: First FNN, 2: Second FNN
NUM_CLIENTS_TEST = 50
NUM_EPOCHS = 5
BATCH_SIZE = 64
SHUFFLE_BUFFER = 1000
PREFETCH_BUFFER = 10
NUM_ROUNDS_FL = 200
AVERAGING_MODEL = 2  # 0: 'fed_avg', 1: 'fed_prox', 2: 'scaffold'

# 變動參數
NUM_CLASSES_PER_USER = 3  # CIC-IDS2017 有 15 種類別 (BENIGN + 14 攻擊類型)
NUM_CLIENTS_PER_ROUND = [100]  # [10, 50, 100, 200]
PERCENTAGES = [0.75, 1]

# 資料集路徑
DATA_DIR = '../Data/CIC-IDS2017/MachineLearningCVE/'

# 類別映射
LABEL_MAPPING = {
    'BENIGN': 0,
    'FTP-Patator': 1,
    'SSH-Patator': 2,
    'DoS slowloris': 3,
    'DoS Slowhttptest': 4,
    'DoS Hulk': 5,
    'DoS GoldenEye': 6,
    'Heartbleed': 7,
    'Web Attack \x96 Brute Force': 8,
    'Web Attack \x96 XSS': 9,
    'Web Attack \x96 Sql Injection': 10,
    'Infiltration': 11,
    'Bot': 12,
    'PortScan': 13,
    'DDoS': 14,
}
NUM_CLASSES = len(LABEL_MAPPING)
NUM_FEATURES = 70  # CIC-IDS2017 原有 78 個特徵，移除 8 個常數特徵後剩 70 個

# ============================================================
# PSO PARAMETERS (粒子群最佳化參數)
# ============================================================

PSO_NUM_PARTICLES = 20       # 粒子數量
PSO_MAX_ITER = 10            # PSO 每個 FL round 的最大迭代次數
PSO_W = 0.7                  # 慣性權重 (inertia weight)
PSO_W_MIN = 0.4              # 慣性權重最小值（線性遞減）
PSO_W_MAX = 0.9              # 慣性權重最大值（線性遞減）
PSO_C1 = 1.5                 # 個體學習因子 (cognitive/personal best)
PSO_C2 = 2.0                 # 社會學習因子 (social/global best)
PSO_V_MAX = 0.5              # 最大速度限制

# 適應度函數中各指標的權重
FITNESS_WEIGHT_ACC = 0.4         # 歷史準確率改善（accuracy improvement）
FITNESS_WEIGHT_LOSS = 0.3        # 歷史損失改善（loss reduction）
FITNESS_WEIGHT_DIVERSITY = 0.2   # 類別多樣性（class diversity）
FITNESS_WEIGHT_FRESHNESS = 0.1   # 新鮮度（優先選擇較少參與的 client）


# ============================================================
# 1. METHODS (資料處理方法 — 與原始版本相同)
# ============================================================

def load_and_preprocess_data():
    """載入並預處理 CIC-IDS2017 資料集"""
    csv_files = [
        'Monday-WorkingHours.pcap_ISCX.csv',
        'Tuesday-WorkingHours.pcap_ISCX.csv',
        'Wednesday-workingHours.pcap_ISCX.csv',
        'Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv',
        'Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv',
        'Friday-WorkingHours-Morning.pcap_ISCX.csv',
        'Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv',
        'Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv',
    ]
    
    dfs = []
    for f in csv_files:
        filepath = os.path.join(DATA_DIR, f)
        if os.path.exists(filepath):
            df = pd.read_csv(filepath, low_memory=False)
            # 清理欄位名稱
            df.columns = df.columns.str.strip()
            dfs.append(df)
            print(f"  Loaded {f}: {len(df)} records")
    
    data = pd.concat(dfs, ignore_index=True)
    print(f"Total records: {len(data)}")
    
    # 取得特徵欄位 (排除 Label)
    feature_cols = [col for col in data.columns if col != 'Label']
    
    # 處理無限值和 NaN
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna()
    
    # 確保特徵是數值型
    for col in feature_cols:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    data = data.dropna()
    
    # 正規化特徵 (使用 StandardScaler)
    X = data[feature_cols].values.astype(np.float32)
    
    # 移除常數特徵（標準差為 0 的特徵）
    feature_std = X.std(axis=0)
    valid_features = feature_std > 0
    X = X[:, valid_features]
    print(f"  Removed {(~valid_features).sum()} constant features")
    print(f"  Remaining features: {valid_features.sum()}")
    
    # 使用 StandardScaler 進行標準化
    scaler = StandardScaler()
    X = scaler.fit_transform(X).astype(np.float32)
    
    # 處理標籤
    data['Label'] = data['Label'].str.strip()
    # 處理未知標籤
    data['Label'] = data['Label'].apply(lambda x: x if x in LABEL_MAPPING else 'BENIGN')
    y = data['Label'].map(LABEL_MAPPING).values.astype(np.int32)
    
    # === 平衡資料集：對 BENIGN 類別進行欠採樣 ===
    benign_mask = (y == 0)
    attack_mask = (y != 0)
    
    benign_indices = np.where(benign_mask)[0]
    attack_indices = np.where(attack_mask)[0]
    
    # 將 BENIGN 樣本數量減少到攻擊樣本的 2 倍
    n_attacks = len(attack_indices)
    n_benign_keep = min(len(benign_indices), n_attacks * 2)
    
    np.random.seed(42)  # 確保可重現性
    benign_keep_indices = np.random.choice(benign_indices, n_benign_keep, replace=False)
    
    # 合併平衡後的索引
    balanced_indices = np.concatenate([benign_keep_indices, attack_indices])
    np.random.shuffle(balanced_indices)
    
    X = X[balanced_indices]
    y = y[balanced_indices]
    
    print(f"  Class balancing: BENIGN {len(benign_indices)} -> {n_benign_keep}, Attacks: {n_attacks}")
    print(f"  Balanced dataset: {len(X)} records (BENIGN: {(y==0).sum()}, Attacks: {(y!=0).sum()})")
    # === 平衡結束 ===
    
    print(f"After preprocessing: {len(X)} records, {X.shape[1]} features")
    
    return X, y


def split_data_to_clients(X, y, num_clients):
    """將資料分割給多個 clients (模擬聯邦學習場景)"""
    # 打亂資料
    indices = np.random.permutation(len(X))
    X = X[indices]
    y = y[indices]
    
    # 平均分配給 clients
    client_data = {}
    samples_per_client = len(X) // num_clients
    
    for i in range(num_clients):
        start_idx = i * samples_per_client
        end_idx = start_idx + samples_per_client if i < num_clients - 1 else len(X)
        client_data[i] = {
            'x': X[start_idx:end_idx],
            'y': y[start_idx:end_idx]
        }
    
    return client_data


def create_client_dataset(client_data, client_id):
    """為特定 client 建立 TensorFlow Dataset"""
    data = client_data[client_id]
    dataset = tf.data.Dataset.from_tensor_slices({
        'features': data['x'],
        'label': data['y']
    })
    return dataset


# Pre-processing function
def preprocess(dataset):
    def batch_format_fn(element):
        """Format the batch as an OrderedDict."""
        return collections.OrderedDict(
            x=tf.reshape(element['features'], [-1, NUM_FEATURES]),
            y=tf.reshape(element['label'], [-1, 1]))

    return dataset.repeat(NUM_EPOCHS).shuffle(SHUFFLE_BUFFER, seed=1).batch(
        BATCH_SIZE).map(batch_format_fn).prefetch(PREFETCH_BUFFER)


# Make data federated
def make_federated_data(client_data, client_ids, allowed_classes_dict=None):
    datasets = []
    for client_id in client_ids:
        ds = create_client_dataset(client_data, client_id)
        
        # 如果有類別限制，進行過濾
        if allowed_classes_dict is not None and client_id in allowed_classes_dict:
            allowed = allowed_classes_dict[client_id]
            ds = ds.filter(lambda x: tf.reduce_any(tf.equal(x['label'], allowed)))
        
        datasets.append(preprocess(ds))
    return datasets


# Define an NN model for CIC-IDS2017
def create_keras_model():
    if SELECTED_MODEL == 'First FNN':
        return tf.keras.models.Sequential([
            tf.keras.layers.InputLayer(input_shape=(NUM_FEATURES,)),
            tf.keras.layers.Dense(512, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(NUM_CLASSES, kernel_initializer='zeros'),
            tf.keras.layers.Softmax(),
        ])
    elif SELECTED_MODEL == 'Second FNN':
        return tf.keras.models.Sequential([
            tf.keras.layers.InputLayer(input_shape=(NUM_FEATURES,)),
            tf.keras.layers.Dense(512, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(256, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(NUM_CLASSES, kernel_initializer='zeros'),
            tf.keras.layers.Softmax(),
        ])


# ============================================================
# 2. PSO CLIENT SELECTION (粒子群最佳化客戶端選擇)
# ============================================================

class ClientHistoryTracker:
    """追蹤每個 client 的歷史訓練貢獻
    
    記錄每個 client 參與訓練後對全域模型的貢獻度，
    作為 PSO 適應度函數的評估依據。
    """
    
    def __init__(self, client_ids):
        self.client_ids = list(client_ids)
        self.num_clients = len(self.client_ids)
        
        # 每個 client 的歷史紀錄
        self.participation_count = {cid: 0 for cid in self.client_ids}  # 參與次數
        self.cumulative_acc_improvement = {cid: 0.0 for cid in self.client_ids}  # 累計準確率改善
        self.cumulative_loss_reduction = {cid: 0.0 for cid in self.client_ids}  # 累計損失下降
        self.last_participated_round = {cid: -1 for cid in self.client_ids}  # 上次參與的回合
        
        # 類別分佈紀錄（用於多樣性計算）
        self.client_class_distribution = {}  # {client_id: {class_id: count}}
    
    def register_client_classes(self, client_id, labels):
        """註冊 client 的資料類別分佈"""
        unique, counts = np.unique(labels, return_counts=True)
        self.client_class_distribution[client_id] = dict(zip(unique.tolist(), counts.tolist()))
    
    def update(self, round_num, selected_clients, acc_before, acc_after, loss_before, loss_after):
        """在一輪訓練後更新選中 client 的歷史紀錄
        
        Args:
            round_num: 當前回合編號
            selected_clients: 本輪選中的 client 列表
            acc_before: 訓練前的驗證準確率
            acc_after: 訓練後的驗證準確率
            loss_before: 訓練前的驗證損失
            loss_after: 訓練後的驗證損失
        """
        # [BugFix] 防禦 NaN：TFF 回傳的指標可能包含 NaN 或 Inf
        acc_before = float(acc_before) if np.isfinite(acc_before) else 0.0
        acc_after = float(acc_after) if np.isfinite(acc_after) else 0.0
        loss_before = float(loss_before) if np.isfinite(loss_before) else 0.0
        loss_after = float(loss_after) if np.isfinite(loss_after) else 0.0
        
        acc_improvement = max(0.0, acc_after - acc_before)
        loss_reduction = max(0.0, loss_before - loss_after)
        
        # 將改善量平均分配給參與的 client（每個 client 貢獻等份）
        n_selected = len(selected_clients)
        per_client_acc = acc_improvement / n_selected if n_selected > 0 else 0.0
        per_client_loss = loss_reduction / n_selected if n_selected > 0 else 0.0
        
        for cid in selected_clients:
            self.participation_count[cid] += 1
            self.cumulative_acc_improvement[cid] += per_client_acc
            self.cumulative_loss_reduction[cid] += per_client_loss
            self.last_participated_round[cid] = round_num
    
    def get_client_score(self, client_id, current_round):
        """計算單個 client 的綜合評分（用於 PSO 適應度）
        
        評分越高，代表該 client 對訓練越有價值。
        
        Returns:
            score: float, 綜合評分
        """
        # 1. 歷史準確率改善（正規化）
        # [BugFix] 使用 np.nanmax 避免 NaN 傳播，並檢查全零情況
        acc_scores = np.array(list(self.cumulative_acc_improvement.values()))
        max_acc = np.nanmax(acc_scores) if len(acc_scores) > 0 else 0.0
        if not np.isfinite(max_acc) or max_acc <= 0:
            max_acc = 1.0
        raw_acc = self.cumulative_acc_improvement[client_id]
        acc_score = raw_acc / max_acc if np.isfinite(raw_acc) else 0.0
        
        # 2. 歷史損失改善（正規化）
        loss_scores = np.array(list(self.cumulative_loss_reduction.values()))
        max_loss = np.nanmax(loss_scores) if len(loss_scores) > 0 else 0.0
        if not np.isfinite(max_loss) or max_loss <= 0:
            max_loss = 1.0
        raw_loss = self.cumulative_loss_reduction[client_id]
        loss_score = raw_loss / max_loss if np.isfinite(raw_loss) else 0.0
        
        # 3. 類別多樣性分數
        diversity_score = 0.0
        if client_id in self.client_class_distribution:
            num_classes_held = len(self.client_class_distribution[client_id])
            diversity_score = num_classes_held / NUM_CLASSES
        
        # 4. 新鮮度分數（鼓勵探索較少被選中的 client）
        rounds_since_last = current_round - self.last_participated_round[client_id]
        # 使用 sigmoid 型函數，越久沒參與分數越高，但有上限
        freshness_score = 1.0 - np.exp(-0.1 * rounds_since_last)
        
        # 加權綜合
        score = (FITNESS_WEIGHT_ACC * acc_score +
                 FITNESS_WEIGHT_LOSS * loss_score +
                 FITNESS_WEIGHT_DIVERSITY * diversity_score +
                 FITNESS_WEIGHT_FRESHNESS * freshness_score)
        
        # [BugFix] 最終防禦：確保回傳值是有效數字
        return score if np.isfinite(score) else 0.0


class PSOClientSelector:
    """基於粒子群最佳化的客戶端選擇器
    
    使用 PSO 演算法在每個通訊回合中選擇最優的 client 子集參與訓練。
    
    粒子的每個維度代表一個 client 的選擇權重（0~1 之間），
    權重越高表示越應該被選中。最終選擇權重最大的 top-k 個 client。
    
    適應度函數結合了 client 的歷史貢獻度、類別多樣性、和探索性。
    """
    
    def __init__(self, candidate_client_ids, num_to_select, history_tracker):
        """
        Args:
            candidate_client_ids: 候選 client ID 列表
            num_to_select: 每輪要選擇的 client 數量
            history_tracker: ClientHistoryTracker 實例
        """
        self.candidate_ids = np.array(candidate_client_ids)
        self.num_candidates = len(candidate_client_ids)
        self.num_to_select = num_to_select
        self.history = history_tracker
        
        # PSO 粒子初始化
        # 位置：每個維度是對應 client 的選擇權重，範圍 [0, 1]
        self.positions = np.random.uniform(0, 1, (PSO_NUM_PARTICLES, self.num_candidates))
        # 速度：初始速度為小隨機值
        self.velocities = np.random.uniform(-0.1, 0.1, (PSO_NUM_PARTICLES, self.num_candidates))
        
        # 個體最佳 (personal best)
        self.pbest_positions = self.positions.copy()
        self.pbest_fitness = np.full(PSO_NUM_PARTICLES, -np.inf)
        
        # 全域最佳 (global best)
        self.gbest_position = self.positions[0].copy()
        self.gbest_fitness = -np.inf
        
        # === 收斂歷程記錄 ===
        # convergence_history[round_num] = list of gbest_fitness per PSO iteration
        self.convergence_history = {}
        # 每輪最終的 gbest_fitness
        self.round_best_fitness = []
    
    def _compute_fitness(self, position, current_round):
        """計算一個粒子（選擇方案）的適應度
        
        適應度 = 被選中 client 的綜合評分加總 + 多樣性獎勵
        
        Args:
            position: shape (num_candidates,), 每個 client 的選擇權重
            current_round: 當前的 FL 回合數
            
        Returns:
            fitness: float, 適應度值（越大越好）
        """
        # 根據位置向量選出 top-k 個 client
        selected_indices = np.argsort(position)[-self.num_to_select:]
        selected_clients = self.candidate_ids[selected_indices]
        
        # 1. 計算被選 client 的綜合評分總和
        total_score = 0.0
        for cid in selected_clients:
            total_score += self.history.get_client_score(cid, current_round)
        
        # 2. 多樣性獎勵：選中的 client 們涵蓋越多不同類別越好
        covered_classes = set()
        for cid in selected_clients:
            if cid in self.history.client_class_distribution:
                covered_classes.update(self.history.client_class_distribution[cid].keys())
        diversity_bonus = len(covered_classes) / NUM_CLASSES
        
        # 3. 平衡獎勵：避免總是選擇同一批 client（鼓勵探索）
        participation_counts = [self.history.participation_count[cid] for cid in selected_clients]
        if max(participation_counts) > 0:
            # 參與次數的變異係數越小（越均衡）越好
            mean_count = np.mean(participation_counts)
            std_count = np.std(participation_counts)
            balance_score = 1.0 / (1.0 + std_count / (mean_count + 1e-6))
        else:
            balance_score = 1.0  # 初始時所有 client 都沒參與過，視為完美平衡
        
        fitness = total_score + 0.5 * diversity_bonus + 0.3 * balance_score
        # [BugFix] 防止 NaN fitness 導致 gbest 永遠不更新
        return fitness if np.isfinite(fitness) else 0.0
    
    def select_clients(self, current_round):
        """使用 PSO 演算法選擇最優的 client 子集
        
        Args:
            current_round: 當前 FL 回合數
            
        Returns:
            selected_client_ids: 選中的 client ID numpy array
        """
        # 在前幾輪（冷啟動期）使用隨機選擇，以收集足夠的歷史資料
        WARMUP_ROUNDS = 5
        if current_round < WARMUP_ROUNDS:
            selected = np.random.choice(
                self.candidate_ids, self.num_to_select, replace=False
            )
            return selected
        
        # 線性遞減慣性權重（隨 FL 回合遞減，從 W_MAX 到 W_MIN）
        w = PSO_W_MAX - (PSO_W_MAX - PSO_W_MIN) * (current_round / NUM_ROUNDS_FL)
        
        # ============================================================
        # [Fix] 每個 FL round 重新初始化粒子，防止過早收斂
        # 
        # 原問題：粒子在第一次 PSO 優化後全部向 gbest 靠攏，
        # 後續輪次即使 fitness landscape 改變也無法探索新組合。
        #
        # 修復：每輪重新隨機初始化粒子，但保留上一輪的 gbest
        # 作為精英粒子（particle 0），讓 PSO 從新的搜索空間出發，
        # 同時不丟失歷史最佳解的資訊。
        # ============================================================
        
        # 保存上一輪的 gbest 作為精英種子
        prev_gbest = self.gbest_position.copy()
        
        # 重新初始化所有粒子的位置和速度
        self.positions = np.random.uniform(0, 1, (PSO_NUM_PARTICLES, self.num_candidates))
        self.velocities = np.random.uniform(-0.1, 0.1, (PSO_NUM_PARTICLES, self.num_candidates))
        
        # 精英策略：particle 0 從上一輪 gbest 出發（加小擾動避免完全相同）
        self.positions[0] = prev_gbest + np.random.normal(0, 0.05, self.num_candidates)
        self.positions[0] = np.clip(self.positions[0], 0, 1)
        
        # 重置本輪的 pbest 和 gbest
        self.pbest_positions = self.positions.copy()
        self.pbest_fitness = np.full(PSO_NUM_PARTICLES, -np.inf)
        self.gbest_fitness = -np.inf
        self.gbest_position = self.positions[0].copy()
        
        # PSO 迭代
        iteration_fitness_log = []  # 記錄本輪每次迭代的 gbest_fitness
        
        for iteration in range(PSO_MAX_ITER):
            for i in range(PSO_NUM_PARTICLES):
                # 計算當前粒子的適應度
                fitness = self._compute_fitness(self.positions[i], current_round)
                
                # 更新個體最佳
                if fitness > self.pbest_fitness[i]:
                    self.pbest_fitness[i] = fitness
                    self.pbest_positions[i] = self.positions[i].copy()
                
                # 更新全域最佳
                if fitness > self.gbest_fitness:
                    self.gbest_fitness = fitness
                    self.gbest_position = self.positions[i].copy()
            
            # 記錄本次迭代後的 gbest_fitness
            iteration_fitness_log.append(self.gbest_fitness)
            
            # 更新所有粒子的速度和位置
            for i in range(PSO_NUM_PARTICLES):
                r1 = np.random.random(self.num_candidates)
                r2 = np.random.random(self.num_candidates)
                
                # 速度更新公式：v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x)
                cognitive = PSO_C1 * r1 * (self.pbest_positions[i] - self.positions[i])
                social = PSO_C2 * r2 * (self.gbest_position - self.positions[i])
                self.velocities[i] = w * self.velocities[i] + cognitive + social
                
                # 限制速度範圍
                self.velocities[i] = np.clip(self.velocities[i], -PSO_V_MAX, PSO_V_MAX)
                
                # 位置更新
                self.positions[i] += self.velocities[i]
                
                # 將位置限制在 [0, 1] 範圍
                self.positions[i] = np.clip(self.positions[i], 0, 1)
        
        # 儲存本輪的收斂歷程
        self.convergence_history[current_round] = iteration_fitness_log
        self.round_best_fitness.append(self.gbest_fitness)
        
        # 使用全域最佳位置來選擇 client
        selected_indices = np.argsort(self.gbest_position)[-self.num_to_select:]
        selected_client_ids = self.candidate_ids[selected_indices]

        return selected_client_ids


# ============================================================
# 2b. SCAFFOLD TRAINER（AVERAGING_MODEL == 2）
# ============================================================

class ScaffoldTrainer:
    """SCAFFOLD (Karimireddy et al. 2020) 手動實作，作為 AVERAGING_MODEL == 2。

    維護全域模型 x、全域控制變數 c，以及每個 client 的本地控制變數 c_i
    （放 Python dict，跨回合持久化，沿用 ClientHistoryTracker 的外部狀態模式）。
    以 tf.GradientTape 手動跑 local SGD，每步梯度加入 (-c_i + c) 校正項以壓抑
    client drift。控制變數只作用於 trainable 變數；non-trainable（BatchNorm
    移動統計）以 FedAvg 式簡單平均聚合。透過 get_model_weights() 回傳
    tff.learning.models.ModelWeights，與 mode 0/1 共用同一套 fed_evaluation。
    """

    def __init__(self, candidate_client_ids, lr_client, lr_server):
        """
        Args:
            candidate_client_ids: 該次 run 的候選 client 池（PSO 選擇範圍）。
                其長度即 SCAFFOLD 控制變數更新式中的 N。
            lr_client: 本地學習率 η_l。
            lr_server: 伺服器學習率 η_g。
        """
        self.candidate_ids = list(candidate_client_ids)
        self.num_candidates = len(self.candidate_ids)  # SCAFFOLD 的 N
        self.lr_client = lr_client
        self.lr_server = lr_server
        self.loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

        # 全域模型 x（含 non-trainable）
        self.global_model = create_keras_model()

        # 全域控制變數 c：對應 trainable 變數，初始全 0
        self.c = [tf.zeros_like(v) for v in self.global_model.trainable_variables]

        # 每個 client 的本地控制變數 c_i（lazily 初始化為 0）
        self.client_c = {}

    def next(self, selected_ids, train_datasets):
        """執行一回合 SCAFFOLD，回傳本回合所有 client 所有 batch 的平均 loss。"""
        model = self.global_model

        # round 起始的全域權重快照
        x_trainable = [tf.identity(v) for v in model.trainable_variables]
        x_non_trainable = [tf.identity(v) for v in model.non_trainable_variables]

        sum_delta_y = [tf.zeros_like(v) for v in model.trainable_variables]
        sum_delta_c = [tf.zeros_like(v) for v in model.trainable_variables]
        sum_non_trainable = [tf.zeros_like(v) for v in model.non_trainable_variables]
        n_effective = 0
        total_loss = 0.0
        total_batches = 0

        for cid, dataset in zip(selected_ids, train_datasets):
            # 取／初始化本地控制變數 c_i
            c_i = self.client_c.get(int(cid))
            if c_i is None:
                c_i = [tf.zeros_like(v) for v in model.trainable_variables]

            # 重設本地模型為全域 x
            for var, xv in zip(model.trainable_variables, x_trainable):
                var.assign(xv)
            for var, xv in zip(model.non_trainable_variables, x_non_trainable):
                var.assign(xv)

            # 本地訓練：每步梯度加 (-c_i + c) 校正
            sum_loss = 0.0
            k = 0
            for batch in dataset:
                with tf.GradientTape() as tape:
                    preds = model(batch['x'], training=True)
                    loss = self.loss_fn(batch['y'], preds)
                grads = tape.gradient(loss, model.trainable_variables)
                for var, g, ci, cg in zip(model.trainable_variables, grads, c_i, self.c):
                    if g is None:
                        continue
                    var.assign_sub(self.lr_client * (g - ci + cg))
                loss_val = float(loss)
                if np.isfinite(loss_val):
                    sum_loss += loss_val
                k += 1

            if k == 0:
                continue  # 該 client 過濾後無資料：跳過，不更新 c_i、不計入聚合

            y_trainable = [tf.identity(v) for v in model.trainable_variables]
            y_non_trainable = [tf.identity(v) for v in model.non_trainable_variables]

            # Δy = y - x
            delta_y = [y - x for y, x in zip(y_trainable, x_trainable)]
            # Option II：c_i+ = c_i - c + (x - y) / (K * η_l)
            new_c_i = [ci - cg + (x - y) / (k * self.lr_client)
                       for ci, cg, x, y in zip(c_i, self.c, x_trainable, y_trainable)]
            delta_c_i = [nc - ci for nc, ci in zip(new_c_i, c_i)]
            self.client_c[int(cid)] = new_c_i

            sum_delta_y = [s + d for s, d in zip(sum_delta_y, delta_y)]
            sum_delta_c = [s + d for s, d in zip(sum_delta_c, delta_c_i)]
            sum_non_trainable = [s + y for s, y in zip(sum_non_trainable, y_non_trainable)]
            n_effective += 1
            total_loss += sum_loss
            total_batches += k

        # 本回合無有效 client：還原全域權重並回傳 0
        if n_effective == 0:
            for var, xv in zip(model.trainable_variables, x_trainable):
                var.assign(xv)
            for var, xv in zip(model.non_trainable_variables, x_non_trainable):
                var.assign(xv)
            return 0.0

        # ---- Server 聚合 ----
        # 全域模型：x ← x + η_g · mean(Δy)
        mean_delta_y = [s / n_effective for s in sum_delta_y]
        new_trainable = [x + self.lr_server * d
                         for x, d in zip(x_trainable, mean_delta_y)]
        # non-trainable：FedAvg 式簡單平均
        new_non_trainable = [s / n_effective for s in sum_non_trainable]
        # 全域控制變數：c ← c + (|S|/N) · mean(Δc)
        s_over_n = n_effective / self.num_candidates if self.num_candidates > 0 else 0.0
        mean_delta_c = [s / n_effective for s in sum_delta_c]
        self.c = [cg + s_over_n * d for cg, d in zip(self.c, mean_delta_c)]

        # 寫回全域模型
        for var, nv in zip(model.trainable_variables, new_trainable):
            var.assign(nv)
        for var, nv in zip(model.non_trainable_variables, new_non_trainable):
            var.assign(nv)

        avg_loss = total_loss / total_batches if total_batches > 0 else 0.0
        return avg_loss if np.isfinite(avg_loss) else 0.0

    def get_model_weights(self):
        """回傳與 fed_evaluation 相容的 ModelWeights（供評估與最終存檔）。"""
        return tff.learning.models.ModelWeights(
            trainable=[tf.identity(v) for v in self.global_model.trainable_variables],
            non_trainable=[tf.identity(v) for v in self.global_model.non_trainable_variables],
        )


# ============================================================
# 2. LOAD DATA (載入資料 — 與原始版本相同)
# ============================================================

print("Loading CIC-IDS2017 dataset...")
X, y = load_and_preprocess_data()

# 分割成 train 和 test (80/20)
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# 分割給 clients
NUM_TOTAL_CLIENTS = 200
train_client_data = split_data_to_clients(X_train, y_train, NUM_TOTAL_CLIENTS)
test_client_data = split_data_to_clients(X_test, y_test, min(NUM_TOTAL_CLIENTS, 100))

# Client IDs
client_ids_list_ix = list(range(NUM_TOTAL_CLIENTS))
test_client_ids_list = list(range(min(NUM_TOTAL_CLIENTS, 100)))

# 先隨機抽 client 專屬的 class set，放進全域 dict，避免每次都重新抽
CLIENT_ALLOWED_CLASSES = {
    i: np.random.choice(NUM_CLASSES, NUM_CLASSES_PER_USER, replace=False).astype(np.int32)
    for i in client_ids_list_ix
}

# 建立 sample dataset 以定義模型規格
sample_ds = create_client_dataset(train_client_data, 0)
preprocessed_sample = preprocess(sample_ds)


# Model constructor (needed to be passed to TFF, instead of a model instance)
def model_fn():
    keras_model = create_keras_model()
    return tff.learning.models.from_keras_model(
        keras_model,
        input_spec=preprocessed_sample.element_spec,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(),
                 tf.keras.metrics.MeanAbsoluteError()]
    )


fed_evaluation = tff.learning.algorithms.build_fed_eval(model_fn)

# Define the iterative process to be followed for training both clients and the server
LEARNING_RATE_CLIENT = 0.005
LEARNING_RATE_SERVER = 1.00
PROXIMAL_MU = 0.1  # FedProx 近端項強度 μ；僅在 AVERAGING_MODEL == 1 時生效（μ=0 等同 FedAvg，越大越壓抑 client drift）

if AVERAGING_MODEL == 0:
    iterative_process = tff.learning.algorithms.build_weighted_fed_avg(
        model_fn,
        client_optimizer_fn=lambda: tf.keras.optimizers.SGD(learning_rate=LEARNING_RATE_CLIENT),
        server_optimizer_fn=lambda: tf.keras.optimizers.SGD(learning_rate=LEARNING_RATE_SERVER))
elif AVERAGING_MODEL == 1:
    iterative_process = tff.learning.algorithms.build_weighted_fed_prox(
        model_fn,
        proximal_strength=PROXIMAL_MU,
        client_optimizer_fn=lambda: tf.keras.optimizers.SGD(learning_rate=LEARNING_RATE_CLIENT),
        server_optimizer_fn=lambda: tf.keras.optimizers.SGD(learning_rate=LEARNING_RATE_SERVER))
elif AVERAGING_MODEL == 2:
    # SCAFFOLD 走手動路徑：不建 TFF iterative_process，改於各 run 內建立 ScaffoldTrainer
    iterative_process = None
else:
    print("Unknown averaging model: {}".format(AVERAGING_MODEL))

# Compute the size of the model, based on its parameters
mock_model = create_keras_model()
number_of_model_parameters = mock_model.count_params()
print("Number of parameters: {}".format(number_of_model_parameters))
transaction_size = number_of_model_parameters * 2 / 1000000
print("Model (transaction) size: {}".format(transaction_size))


# ============================================================
# 3. INITIALIZE CLIENT HISTORY TRACKER
#    (初始化 Client 歷史追蹤器，記錄每個 client 的類別分佈)
# ============================================================

print("\n[PSO] Initializing Client History Tracker...")
history_tracker = ClientHistoryTracker(client_ids_list_ix)

# 註冊每個 client 的資料類別分佈（用於多樣性評估）
for cid in client_ids_list_ix:
    labels = train_client_data[cid]['y']
    # 考慮 allowed classes 過濾後的有效標籤
    if cid in CLIENT_ALLOWED_CLASSES:
        allowed = CLIENT_ALLOWED_CLASSES[cid]
        mask = np.isin(labels, allowed)
        effective_labels = labels[mask]
    else:
        effective_labels = labels
    history_tracker.register_client_classes(cid, effective_labels)

print(f"[PSO] Registered class distributions for {len(client_ids_list_ix)} clients")


# ============================================================
# 4. TRAIN A MODEL WITH PSO CLIENT SELECTION
#    (使用 PSO 客戶端選擇的聯邦學習訓練)
# ============================================================

eval_state = fed_evaluation.initialize()
for m in NUM_CLIENTS_PER_ROUND:

    print(' + Number of clients: ' + str(m))
    # Take a subset of the dataset
    subset_ix = np.random.choice(client_ids_list_ix, min(m, len(client_ids_list_ix)), replace=False)

    for percentage in PERCENTAGES:

        print(f'     -{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} START  Percentage of clients participating in each round:{percentage}')
        monitor = TrainingMonitor()

        train_loss = []
        train_accuracy = []
        test_loss = []
        test_accuracy = []
        eval_loss = []
        eval_accuracy = []
        training_time = []
        iteration_time = []

        # === PSO: 初始化本輪的 PSO 選擇器 ===
        num_selected = max(1, round(len(subset_ix) * percentage))
        pso_selector = PSOClientSelector(
            candidate_client_ids=subset_ix,
            num_to_select=num_selected,
            history_tracker=history_tracker
        )
        print(f'     [PSO] Initialized: {len(subset_ix)} candidates, selecting {num_selected} per round')
        print(f'     [PSO] Warmup rounds: 5 (random selection), then PSO optimization')
        # === PSO 初始化結束 ===

        # Initialize the server state
        if AVERAGING_MODEL == 2:
            scaffold_trainer = ScaffoldTrainer(
                candidate_client_ids=subset_ix,
                lr_client=LEARNING_RATE_CLIENT,
                lr_server=LEARNING_RATE_SERVER,
            )
            state = None
        else:
            state = iterative_process.initialize()
        
        # 用於追蹤 PSO 適應度函數所需的前一輪評估指標
        prev_eval_acc = 0.0
        prev_eval_loss = float('inf')

        # Iterate for each communication round in FL
        for round_num in range(0, NUM_ROUNDS_FL):

            round_time_start = time.time()

            # ====================================================
            # PSO CLIENT SELECTION（取代原本的隨機選擇）
            # 原始: training_ixs = np.random.choice(subset_ix, num_selected, replace=False)
            # 新版: training_ixs = pso_selector.select_clients(round_num)
            # ====================================================
            training_ixs = pso_selector.select_clients(round_num)
            
            # 每 20 輪印出 PSO 選擇資訊
            if round_num % 20 == 0:
                selection_method = "Random (warmup)" if round_num < 5 else "PSO"
                print(f'       Round {round_num}: [{selection_method}] selected clients: {sorted(training_ixs)[:10]}...')
            
            train_datasets = make_federated_data(train_client_data, training_ixs, CLIENT_ALLOWED_CLASSES)
            
            train_time_start = time.time()
            if AVERAGING_MODEL == 2:
                # SCAFFOLD 手動路徑：回傳本回合平均 train loss
                train_loss.append(scaffold_trainer.next(training_ixs, train_datasets))
            else:
                result = iterative_process.next(state, train_datasets)
                state = result.state
                train_metrics = result.metrics
                #  - Get training metrics
                clients_metrics = train_metrics['client_work']
                train_loss.append(clients_metrics['train']['loss'])

            train_time_end = time.time()
            training_time.append(train_time_end - train_time_start)
            
            #  - Get test metrics for users participating in the current round
            test_ixs = [i % len(test_client_ids_list) for i in training_ixs]
            test_datasets = make_federated_data(test_client_data, test_ixs)
            if AVERAGING_MODEL == 2:
                weights = scaffold_trainer.get_model_weights()
            else:
                weights = iterative_process.get_model_weights(state)
            eval_state = fed_evaluation.set_model_weights(eval_state, weights)
            evaluation_output = fed_evaluation.next(eval_state, test_datasets)
            test_metrics = evaluation_output.metrics
            eval_state = evaluation_output.state
            current_test_loss = test_metrics['client_work']['eval']['current_round_metrics']['loss']
            current_test_acc = test_metrics['client_work']['eval']['current_round_metrics']['sparse_categorical_accuracy']
            test_loss.append(current_test_loss)
            test_accuracy.append(current_test_acc)

            # Choose another set of random clients for evaluation
            sample_random_clients_ids = random.sample(test_client_ids_list, min(NUM_CLIENTS_TEST, len(test_client_ids_list)))
            eval_datasets = make_federated_data(test_client_data, sample_random_clients_ids)
            evaluation_output = fed_evaluation.next(eval_state, eval_datasets)
            eval_metrics = evaluation_output.metrics
            eval_state = evaluation_output.state
            current_eval_loss = eval_metrics['client_work']['eval']['current_round_metrics']['loss']
            current_eval_acc = eval_metrics['client_work']['eval']['current_round_metrics']['sparse_categorical_accuracy']
            eval_loss.append(current_eval_loss)
            eval_accuracy.append(current_eval_acc)

            # ====================================================
            # PSO: 更新 Client 歷史紀錄（用於下一輪的適應度計算）
            # ====================================================
            history_tracker.update(
                round_num=round_num,
                selected_clients=training_ixs.tolist() if isinstance(training_ixs, np.ndarray) else list(training_ixs),
                acc_before=prev_eval_acc,
                acc_after=current_eval_acc,
                loss_before=prev_eval_loss,
                loss_after=current_eval_loss
            )
            
            # 更新前一輪指標
            prev_eval_acc = current_eval_acc
            prev_eval_loss = current_eval_loss

            round_time_end = time.time()
            iteration_time.append(round_time_end - round_time_start)


        monitor.info()
        # Create a final model and load the last server weights
        final_model = create_keras_model()
        final_model.compile(
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            optimizer=tf.keras.optimizers.SGD(learning_rate=0.01),
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy(),
                     tf.keras.metrics.MeanAbsoluteError()]
        )
        if AVERAGING_MODEL == 2:
            model_weights = scaffold_trainer.get_model_weights()
        else:
            model_weights = iterative_process.get_model_weights(state)
        model_weights.assign_weights_to(final_model)

        # SAVE THE RESULTS（加入 PSO 標記以便與隨機選擇結果比較）
        OUTPUTS = '../OUTPUTS/output_tensorflow/'
        Subfolders = f'num_classes_{NUM_CLASSES_PER_USER}_{"second_fnn" if SELECTED_MODEL == "Second FNN" else "fnn"}/'
        # SCAFFOLD 結果獨立目錄，避免與 FedAvg/FedProx 混在同一資料夾
        results_root = 'results_cicids_pso_scaffold' if AVERAGING_MODEL == 2 else 'results_cicids_pso'
        model_root = 'CICIDS_PSO_scaffold' if AVERAGING_MODEL == 2 else 'CICIDS_PSO'
        output_dir = f'{OUTPUTS}{results_root}/{Subfolders}/'
        model_dir = f'{OUTPUTS}trained_models/{model_root}/{Subfolders}/'
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)
        tag = 'SecondFNN_' if SELECTED_MODEL == 'Second FNN' else ''
        if AVERAGING_MODEL == 1:
            pso_tag = f'PSO_FedProx_mu{PROXIMAL_MU}_'
        elif AVERAGING_MODEL == 2:
            pso_tag = 'PSO_SCAFFOLD_'
        else:
            pso_tag = 'PSO_'
        final_model.save(f'{model_dir}{tag}{pso_tag}model_CICIDS_{m}_{percentage}.keras')  # Save the model
        np.savetxt(f'{output_dir}{tag}{pso_tag}train_loss_K{m}_{percentage}.txt', np.reshape(train_loss, (1, NUM_ROUNDS_FL)))
        np.savetxt(f'{output_dir}{tag}{pso_tag}test_loss_K{m}_{percentage}.txt', np.reshape(test_loss, (1, NUM_ROUNDS_FL)))
        np.savetxt(f'{output_dir}{tag}{pso_tag}test_accuracy_K{m}_{percentage}.txt', np.reshape(test_accuracy, (1, NUM_ROUNDS_FL)))
        np.savetxt(f'{output_dir}{tag}{pso_tag}eval_loss_K{m}_{percentage}.txt', np.reshape(eval_loss, (1, NUM_ROUNDS_FL)))
        np.savetxt(f'{output_dir}{tag}{pso_tag}eval_accuracy_K{m}_{percentage}.txt', np.reshape(eval_accuracy, (1, NUM_ROUNDS_FL)))
        np.savetxt(f'{output_dir}{tag}{pso_tag}iteration_time_K{m}_{percentage}.txt', np.reshape(iteration_time, (1, NUM_ROUNDS_FL)))
        
        # ============================================================
        # PSO 收斂曲線繪圖
        # ============================================================
        pso_plot_dir = f'{output_dir}pso_convergence/'
        os.makedirs(pso_plot_dir, exist_ok=True)
        
        # --- 圖 1: 每個 FL Round 內部的 PSO 迭代收斂曲線 ---
        # 選取幾個代表性的 round 來繪圖（避免太多曲線）
        rounds_with_history = sorted(pso_selector.convergence_history.keys())
        if len(rounds_with_history) > 0:
            # 選取均勻分佈的 round（最多 8 條曲線）
            num_curves = min(8, len(rounds_with_history))
            step = max(1, len(rounds_with_history) // num_curves)
            sample_rounds = rounds_with_history[::step][:num_curves]
            # 確保最後一個 round 也被包含
            if rounds_with_history[-1] not in sample_rounds:
                sample_rounds.append(rounds_with_history[-1])
            
            fig, ax = plt.subplots(figsize=(10, 6))
            cmap = plt.cm.viridis(np.linspace(0, 1, len(sample_rounds)))
            
            for idx, rnd in enumerate(sample_rounds):
                fitness_log = pso_selector.convergence_history[rnd]
                ax.plot(range(1, len(fitness_log) + 1), fitness_log,
                        marker='o', markersize=4, color=cmap[idx],
                        label=f'Round {rnd}', linewidth=1.5)
            
            ax.set_xlabel('PSO Iteration', fontsize=12)
            ax.set_ylabel('Global Best Fitness', fontsize=12)
            ax.set_title(f'PSO Convergence per FL Round\n(K={m}, participation={percentage})', fontsize=14)
            ax.legend(fontsize=9, loc='lower right')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            fig.savefig(f'{pso_plot_dir}{tag}{pso_tag}convergence_per_round_K{m}_{percentage}.png', dpi=150)
            plt.close(fig)
            print(f'     [PSO] Saved per-round convergence plot')
        
        # --- 圖 2: 跨 FL Round 的 PSO gbest fitness 趨勢 ---
        if len(pso_selector.round_best_fitness) > 0:
            fig, ax = plt.subplots(figsize=(12, 5))
            
            # 繪製所有 round 的 gbest fitness（warmup 期用虛線）
            all_fitness = pso_selector.round_best_fitness
            warmup_end = min(5, len(all_fitness))  # warmup = 5 rounds
            
            # warmup 期間沒有 PSO 收斂資料，但 round_best_fitness 從 PSO 開始記錄
            pso_start_round = min(rounds_with_history) if rounds_with_history else 5
            x_axis = list(range(pso_start_round, pso_start_round + len(all_fitness)))
            
            ax.plot(x_axis, all_fitness, color='#2196F3', linewidth=1.5, alpha=0.7, label='gbest fitness')
            
            # 加移動平均線使趨勢更清晰
            if len(all_fitness) >= 10:
                window = min(10, len(all_fitness) // 3)
                moving_avg = np.convolve(all_fitness, np.ones(window)/window, mode='valid')
                ma_x = x_axis[window-1:]
                ax.plot(ma_x, moving_avg, color='#FF5722', linewidth=2.5,
                        label=f'Moving Avg (window={window})')
            
            ax.set_xlabel('FL Round', fontsize=12)
            ax.set_ylabel('PSO Global Best Fitness', fontsize=12)
            ax.set_title(f'PSO Fitness Trend Across FL Rounds\n(K={m}, participation={percentage})', fontsize=14)
            ax.legend(fontsize=10)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            fig.savefig(f'{pso_plot_dir}{tag}{pso_tag}fitness_trend_K{m}_{percentage}.png', dpi=150)
            plt.close(fig)
            print(f'     [PSO] Saved fitness trend plot')
        
        # 儲存收斂數據為文字檔（方便後續分析）
        # 每行 = 一個 FL round 的 PSO 迭代適應度
        convergence_data = []
        for rnd in sorted(pso_selector.convergence_history.keys()):
            convergence_data.append(pso_selector.convergence_history[rnd])
        if convergence_data:
            np.savetxt(f'{output_dir}{tag}{pso_tag}pso_convergence_K{m}_{percentage}.txt',
                       np.array(convergence_data))
            np.savetxt(f'{output_dir}{tag}{pso_tag}pso_round_fitness_K{m}_{percentage}.txt',
                       np.array(pso_selector.round_best_fitness).reshape(1, -1))
        
        print(f'     -{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} SAVED to {output_dir}')
        print(f'     [PSO] Final gbest fitness: {pso_selector.gbest_fitness:.6f}')
