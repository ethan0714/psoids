# 研究方向決定

## 確定日期
2026-02-24

## 重大決策記錄
- **2026-02-24**：決定拋棄區塊鏈（Blockchain）部分，專注於 PSO 客戶端選擇策略。
  - 理由：現有程式碼完全沒有區塊鏈實作，且 PSO client 選擇本身即為完整研究貢獻。

## 研究方向
**PSO 最佳化 Client 選擇策略（PSO-based Client Selection for Federated Learning）**

## 研究題目方向
"PSO-Optimized Client Selection for Federated Learning in Network Intrusion Detection"
「基於粒子群最佳化客戶端選擇之聯邦學習網路入侵偵測系統」

## 核心概念
在聯邦學習的每個通訊回合中，利用 PSO 粒子群最佳化演算法來智慧選擇參與訓練的 client，
取代目前 `federated_CICIDS.py` 中使用的隨機抽樣方式（`np.random.choice`），
以最大化模型收斂速度和準確率。

## 現有程式碼基礎
- 主要檔案：`Code & Results/TensorFlow code/federated_CICIDS.py`
- 資料集：CIC-IDS2017（15 類別，70 特徵）
- 框架：TensorFlow Federated (TFF)
- 聚合策略：FedAvg / FedProx
- 目前的 client 選擇方式：隨機抽樣（第 345 行）
  ```python
  training_ixs = np.random.choice(subset_ix, num_selected, replace=False)
  ```

## PSO 設計構想
- **粒子維度** = client 數量，每個維度代表該 client 被選中的概率/權重
- **適應度函數** = 聚合後的全域模型準確率 + 收斂速度
- **考量因素**：client 數據品質、Non-IID 程度、歷史貢獻度
- **歷史記錄**：使用本地資料結構（如 Python dict）記錄 client 歷史貢獻，作為 PSO 適應度評估依據

## 硬體環境
- CPU: AMD Ryzen 7 7700 (8C/16T)
- GPU: RTX 5070 (12GB VRAM)
- RAM: 48GB
- 預估計算時間：10~30 小時（完整實驗）
