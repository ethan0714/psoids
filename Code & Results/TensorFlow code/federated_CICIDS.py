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
import nest_asyncio
from monitor import TrainingMonitor

nest_asyncio.apply()
np.random.seed(1000)

tf.compat.v1.enable_v2_behavior()
tf.compat.v1.graph_util.extract_sub_graph

# 0. PARAMETERS

SELECTED_MODEL = 'First FNN'  # 1: First FNN, 2: Second FNN
NUM_CLIENTS_TEST = 50
NUM_EPOCHS = 5
BATCH_SIZE = 64
SHUFFLE_BUFFER = 1000
PREFETCH_BUFFER = 10
NUM_ROUNDS_FL = 200  # 快速驗證測試（完整訓練時改為 200）
AVERAGING_MODEL = 0  # 0: 'fed_avg', 1: 'fed_prox'

# 變動參數
NUM_CLASSES_PER_USER = 3  # CIC-IDS2017 有 15 種類別 (BENIGN + 14 攻擊類型)
NUM_CLIENTS_PER_ROUND = [50]  # [10, 50, 100, 200]
PERCENTAGES = [0.1, 0.25, 0.5, 0.75, 1]  # 快速驗證測試（完整訓練時改為 [0.1, 0.25, 0.5, 0.75, 1]）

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
    'Web Attack � Brute Force': 8,
    'Web Attack � XSS': 9,
    'Web Attack � Sql Injection': 10,
    'Infiltration': 11,
    'Bot': 12,
    'PortScan': 13,
    'DDoS': 14,
}
NUM_CLASSES = len(LABEL_MAPPING)
NUM_FEATURES = 70  # CIC-IDS2017 原有 78 個特徵，移除 8 個常數特徵後剩 70 個

# 1. METHODS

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
    # BENIGN (類別 0) 佔 80%，需要減少以避免模型偏向預測 BENIGN
    benign_mask = (y == 0)
    attack_mask = (y != 0)
    
    benign_indices = np.where(benign_mask)[0]
    attack_indices = np.where(attack_mask)[0]
    
    # 將 BENIGN 樣本數量減少到攻擊樣本的 2 倍（或使用全部攻擊樣本）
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
            tf.keras.layers.Dense(512, activation='relu'),  # 增加容量
            tf.keras.layers.Dropout(0.2),  # 降低 dropout 減少欠擬合
            tf.keras.layers.Dense(256, activation='relu'),  # 增加容量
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


# 2. LOAD DATA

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
LEARNING_RATE_CLIENT = 0.005  # 調整學習率以改善收斂速度
LEARNING_RATE_SERVER = 1.00

if AVERAGING_MODEL == 0:
    iterative_process = tff.learning.algorithms.build_weighted_fed_avg(
        model_fn,
        client_optimizer_fn=lambda: tf.keras.optimizers.SGD(learning_rate=LEARNING_RATE_CLIENT),
        server_optimizer_fn=lambda: tf.keras.optimizers.SGD(learning_rate=LEARNING_RATE_SERVER))
elif AVERAGING_MODEL == 1:
    iterative_process = tff.learning.algorithms.build_weighted_fed_prox(
        model_fn,
        proximal_strength=0.1,
        client_optimizer_fn=lambda: tf.keras.optimizers.SGD(learning_rate=LEARNING_RATE_CLIENT),
        server_optimizer_fn=lambda: tf.keras.optimizers.SGD(learning_rate=LEARNING_RATE_SERVER))
else:
    print("Unknown averaging model: {}".format(AVERAGING_MODEL))

# Compute the size of the model, based on its parameters
mock_model = create_keras_model()
number_of_model_parameters = mock_model.count_params()
print("Number of parameters: {}".format(number_of_model_parameters))
transaction_size = number_of_model_parameters * 2 / 1000000
print("Model (transaction) size: {}".format(transaction_size))


# 3. TRAIN A MODEL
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

        # Initialize the server state
        state = iterative_process.initialize()

        # Iterate for each communication round in FL
        for round_num in range(0, NUM_ROUNDS_FL):

            round_time_start = time.time()

            # Training round
            #  - Get a random sample of clients
            num_selected = max(1, round(len(subset_ix) * percentage))
            training_ixs = np.random.choice(subset_ix, num_selected, replace=False)
            train_datasets = make_federated_data(train_client_data, training_ixs, CLIENT_ALLOWED_CLASSES)
            
            train_time_start = time.time()
            result = iterative_process.next(state, train_datasets)
            state = result.state
            train_metrics = result.metrics

            train_time_end = time.time()
            training_time.append(train_time_end - train_time_start)
            #  - Get training metrics
            clients_metrics = train_metrics['client_work']
            train_loss.append(clients_metrics['train']['loss'])
            
            #  - Get test metrics for users participating in the current round
            test_ixs = [i % len(test_client_ids_list) for i in training_ixs]
            test_datasets = make_federated_data(test_client_data, test_ixs)
            weights = iterative_process.get_model_weights(state)
            eval_state = fed_evaluation.set_model_weights(eval_state, weights)
            evaluation_output = fed_evaluation.next(eval_state, test_datasets)
            test_metrics = evaluation_output.metrics
            eval_state = evaluation_output.state
            test_loss.append(test_metrics['client_work']['eval']['current_round_metrics']['loss'])
            test_accuracy.append(test_metrics['client_work']['eval']['current_round_metrics']['sparse_categorical_accuracy'])

            # Choose another set of random clients for evaluation
            sample_random_clients_ids = random.sample(test_client_ids_list, min(NUM_CLIENTS_TEST, len(test_client_ids_list)))
            eval_datasets = make_federated_data(test_client_data, sample_random_clients_ids)
            evaluation_output = fed_evaluation.next(eval_state, eval_datasets)
            eval_metrics = evaluation_output.metrics
            eval_state = evaluation_output.state
            eval_loss.append(eval_metrics['client_work']['eval']['current_round_metrics']['loss'])
            eval_accuracy.append(eval_metrics['client_work']['eval']['current_round_metrics']['sparse_categorical_accuracy'])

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
        model_weights = iterative_process.get_model_weights(state)
        model_weights.assign_weights_to(final_model)

        # SAVE THE RESULTS
        OUTPUTS = '../OUTPUTS/output_tensorflow/'
        Subfolders = f'num_classes_{NUM_CLASSES_PER_USER}_{"second_fnn" if SELECTED_MODEL == "Second FNN" else "fnn"}/'
        output_dir = f'{OUTPUTS}results_cicids/{Subfolders}/'
        model_dir = f'{OUTPUTS}trained_models/CICIDS/{Subfolders}/'
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(model_dir, exist_ok=True)
        tag = 'SecondFNN_' if SELECTED_MODEL == 'Second FNN' else ''
        final_model.save(f'{model_dir}{tag}model_CICIDS_{m}_{percentage}.keras')  # Save the model
        np.savetxt(f'{output_dir}{tag}train_loss_K{m}_{percentage}.txt', np.reshape(train_loss, (1, NUM_ROUNDS_FL)))
        np.savetxt(f'{output_dir}{tag}test_loss_K{m}_{percentage}.txt', np.reshape(test_loss, (1, NUM_ROUNDS_FL)))
        np.savetxt(f'{output_dir}{tag}test_accuracy_K{m}_{percentage}.txt', np.reshape(test_accuracy, (1, NUM_ROUNDS_FL)))
        np.savetxt(f'{output_dir}{tag}eval_loss_K{m}_{percentage}.txt', np.reshape(eval_loss, (1, NUM_ROUNDS_FL)))
        np.savetxt(f'{output_dir}{tag}eval_accuracy_K{m}_{percentage}.txt', np.reshape(eval_accuracy, (1, NUM_ROUNDS_FL)))
        np.savetxt(f'{output_dir}{tag}iteration_time_K{m}_{percentage}.txt', np.reshape(iteration_time, (1, NUM_ROUNDS_FL)))
