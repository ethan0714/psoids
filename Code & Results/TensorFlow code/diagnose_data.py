import numpy as np
import pandas as pd
import os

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

print("=" * 80)
print("CIC-IDS2017 資料集診斷")
print("=" * 80)

# 載入資料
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
        df.columns = df.columns.str.strip()
        dfs.append(df)

data = pd.concat(dfs, ignore_index=True)
print(f"\n1. 原始資料總數: {len(data):,}")

# 處理標籤
data['Label'] = data['Label'].str.strip()
print(f"\n2. 原始類別分布:")
label_counts = data['Label'].value_counts()
for label, count in label_counts.items():
    percentage = count / len(data) * 100
    print(f"   {label:30s}: {count:8,} ({percentage:5.2f}%)")

# 檢查類別不平衡
benign_ratio = label_counts.get('BENIGN', 0) / len(data)
print(f"\n3. BENIGN 類別佔比: {benign_ratio*100:.2f}%")
if benign_ratio > 0.8:
    print("   ⚠️  警告: 嚴重的類別不平衡！BENIGN 佔比超過 80%")

# 預處理後的資料
feature_cols = [col for col in data.columns if col != 'Label']
data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna()

for col in feature_cols:
    data[col] = pd.to_numeric(data[col], errors='coerce')
data = data.dropna()

print(f"\n4. 預處理後資料總數: {len(data):,}")
print(f"   資料損失: {(1 - len(data)/len(pd.concat(dfs)))*100:.2f}%")

# 處理標籤映射
data['Label'] = data['Label'].apply(lambda x: x if x in LABEL_MAPPING else 'BENIGN')
y = data['Label'].map(LABEL_MAPPING).values

print(f"\n5. 最終類別分布:")
unique, counts = np.unique(y, return_counts=True)
for class_id, count in zip(unique, counts):
    label_name = [k for k, v in LABEL_MAPPING.items() if v == class_id][0]
    percentage = count / len(y) * 100
    print(f"   類別 {class_id:2d} ({label_name:30s}): {count:8,} ({percentage:5.2f}%)")

# 檢查特徵範圍
X = data[feature_cols].values.astype(np.float32)
print(f"\n6. 特徵統計:")
print(f"   特徵數量: {X.shape[1]}")
print(f"   特徵最小值範圍: [{X.min():.4f}, {X.min(axis=0).max():.4f}]")
print(f"   特徵最大值範圍: [{X.max(axis=0).min():.4f}, {X.max():.4f}]")
print(f"   特徵平均值: {X.mean():.4f}")
print(f"   特徵標準差: {X.std():.4f}")

# 檢查是否有常數特徵
constant_features = np.where(X.std(axis=0) == 0)[0]
if len(constant_features) > 0:
    print(f"\n   ⚠️  警告: 發現 {len(constant_features)} 個常數特徵（標準差為 0）")

print("\n" + "=" * 80)
print("診斷完成")
print("=" * 80)
