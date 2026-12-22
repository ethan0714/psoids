# SCAFFOLD 聚合演算法 (AVERAGING_MODEL = 2) 設計

日期:2026-08-03
檔案:`Code & Results/TensorFlow code/federated_CICIDS_PSO.py`

## 目標

在 `federated_CICIDS_PSO.py` 新增第三種聯邦學習聚合演算法 **SCAFFOLD**
(Karimireddy et al., 2020),透過 `AVERAGING_MODEL = 2` 切換,與現有
`AVERAGING_MODEL = 0`(FedAvg)、`1`(FedProx)並列,並沿用相同的 PSO 客戶端
選擇與評估流程以維持結果可比性。

## 背景與限制

- TFF 0.84.0 **沒有** `build_scaffold` builder(已確認 `tff.learning.algorithms`
  無此項),故 SCAFFOLD 需自行手動實作。
- 現有 mode 0/1 只需替換一行 builder,並透過 `iterative_process.next(state, data)`
  高階介面驅動整個訓練迴圈。SCAFFOLD 需要維護 server 端全域控制變數與**每個
  client** 的控制變數,無法套用該高階介面,因此 mode 2 走一條獨立的手動訓練路徑。
- 決策:走「真・SCAFFOLD 手動實作」,而非用 MimeLite 代替,以便論文可直接稱為
  SCAFFOLD。

## 演算法規格(Option II 控制變數)

Server 保有全域模型 `x` 與全域控制變數 `c`(與可訓練參數同形狀,初始全 0)。
每個 client `i` 保有本地控制變數 `c_i`(初始全 0)。

每個 FL 回合,對每個被選中的 client `i`:

1. 以全域權重初始化本地模型:`y_i ← x`
2. 本地訓練 K 個 batch 步,每步梯度校正:
   `y_i ← y_i − η_l · (g_i(y_i) − c_i + c)`
   其中 `η_l = LEARNING_RATE_CLIENT = 0.005`,`g_i` 為該 batch 的梯度。
3. 本地訓練結束後更新本地控制變數(Option II):
   `c_i⁺ = c_i − c + (x − y_i) / (K · η_l)`
   其中 K = 該 client 本回合實際處理的 batch 步數。
4. 回傳 `Δy_i = y_i − x` 與 `Δc_i = c_i⁺ − c_i`,並將 `c_i⁺` 存回 client 狀態。

Server 聚合(令 S = 被選中的 client 集合,N = 候選池大小):

- 全域模型:`x ← x + η_g · mean_{i∈S}(Δy_i)`,`η_g = LEARNING_RATE_SERVER = 1.0`
- 全域控制變數:`c ← c + (|S| / N) · mean_{i∈S}(Δc_i)`

### 已確認的設計決策

1. **簡單平均(非 example-weighted)聚合** — 忠於 SCAFFOLD 原論文。這與 mode 0/1
   的 `build_weighted_*`(按樣本數加權)不同,是 SCAFFOLD 公式本身的形式。可比性
   靠「相同 PSO 選擇 + 相同 `fed_evaluation` 評估」維持。
2. **N = `len(subset_ix)` = m**(該次 run 的候選池大小,50 或 100),因為 PSO 只在
   這個池子裡選 client。

### 變數範疇

- 控制變數 `c`、`c_i` 只作用於 **trainable** 變數(有梯度者)。
- non-trainable 變數(Second FNN 的 BatchNorm 移動統計)以 FedAvg 式簡單平均聚合,
  不納入控制變數。First FNN 無 BatchNorm,無此問題。
- 實作上以「聚合各 client 訓練後的全部變數(trainable + non-trainable)」得到新全域
  模型;當 `η_g = 1` 時 trainable 部分等同各 client 最終權重的簡單平均。為正確處理
  `η_g ≠ 1` 的一般情形,trainable 以 `x + η_g·mean(Δy_i)` 更新,non-trainable 以
  簡單平均更新。

## 元件設計

### `ScaffoldTrainer` 類別

放在 `PSOClientSelector` 之後(§2 區塊尾)。每個 `(m, percentage)` run 建立一個新
實例(與 `pso_selector` 同生命週期),使 client 控制變數 dict 隨 run 重置。

狀態:
- `global_model`:一個 `create_keras_model()` 實例,持有全域權重 `x`(含 non-trainable)。
- `c`:全域控制變數,list of tensors,對應 `global_model.trainable_variables`,初始 0。
- `client_c`:`dict[client_id -> list of tensors]`,本地控制變數,lazily 初始化為 0。
- `num_candidates`(= N)、`lr_client`(η_l)、`lr_server`(η_g)。

方法:
- `__init__(candidate_client_ids, lr_client, lr_server)`:建 `global_model`、`c` 全 0、
  `client_c = {}`。
- `next(selected_ids, train_datasets) -> float`:執行一回合 SCAFFOLD,回傳本回合平均
  訓練 loss(對齊現有 `train_loss` 記錄語意)。內部:
  1. 快照全域 trainable 權重 `x` 與全部變數。
  2. 對每個 (client_id, dataset):把 `global_model` 權重設回 `x`(全部變數),取/初始化
     `c_i`,用 `tf.GradientTape` 手動跑 local loop(校正梯度),累計 batch loss 與步數 K,
     算 `Δy_i`、更新 `c_i⁺`、算 `Δc_i`,收集訓練後全部變數。
  3. Server 聚合:trainable `x ← x + η_g·mean(Δy_i)`;non-trainable 簡單平均;
     `c ← c + (|S|/N)·mean(Δc_i)`;把新全域權重寫回 `global_model`。
  4. 回傳所有 client 所有 batch 的平均 loss。
- `get_model_weights() -> tff.learning.models.ModelWeights`:回傳
  `ModelWeights(trainable=global_model.trainable_variables,
  non_trainable=global_model.non_trainable_variables)`,讓現有 `fed_evaluation`
  無縫評估(變數順序與 `model_fn` 的 keras 模型一致)。

Loss 函數:`tf.keras.losses.SparseCategoricalCrossentropy()`(模型末端有 Softmax,
`from_logits=False`),與 `model_fn` 一致。

## 與主迴圈的整合(mode 0/1 完全不動)

切換開關為第 36 行的 `AVERAGING_MODEL` 常數;同時更新其行內註解為
`# 0: 'fed_avg', 1: 'fed_prox', 2: 'scaffold'`。

在下列接觸點加入 `if AVERAGING_MODEL == 2` 分支:

| 位置(約略行號) | mode 0/1(現況) | mode 2(SCAFFOLD) |
|---|---|---|
| builder 區塊 (~609) | 建 `iterative_process` | 略過建 `iterative_process`(設為 `None`);trainer 改於迴圈內建立 |
| 每 run 初始化 (~692) | `state = iterative_process.initialize()` | `scaffold_trainer = ScaffoldTrainer(subset_ix, LEARNING_RATE_CLIENT, LEARNING_RATE_SERVER)` |
| PSO 選擇 (~708) | `pso_selector.select_clients(round_num)` | 不變(PSO 與聚合方式無關) |
| 跑一輪 + train_loss (~715-726) | `iterative_process.next(...)` → `clients_metrics['train']['loss']` | `train_loss_val = scaffold_trainer.next(training_ixs, train_datasets)` |
| 取權重供評估 (~731) | `iterative_process.get_model_weights(state)` | `scaffold_trainer.get_model_weights()` |
| 最終模型存檔取權重 (~781) | `iterative_process.get_model_weights(state)` | `scaffold_trainer.get_model_weights()` |

評估路徑(test/eval 指標,~729-750)本身不變:兩種 mode 都把權重丟給同一個
`fed_evaluation`,確保指標可比。

`pso_tag` 命名(~792)改為三分支:

```python
if AVERAGING_MODEL == 1:
    pso_tag = f'PSO_FedProx_mu{PROXIMAL_MU}_'
elif AVERAGING_MODEL == 2:
    pso_tag = 'PSO_SCAFFOLD_'
else:
    pso_tag = 'PSO_'
```

輸出檔名、模型檔、PSO 收斂圖沿用既有格式,僅前綴不同(例如
`PSO_SCAFFOLD_eval_accuracy_K50_0.5.txt`)。

## 錯誤處理

- 沿用現有 `[BugFix]` 的 NaN/Inf 防禦精神:`next()` 回傳的平均 loss 若非有限值,
  回傳 0.0,避免污染 `train_loss` 陣列與 PSO 歷史。
- K = 0(client 過濾後無資料)時跳過該 client 的控制變數更新,不計入聚合平均,
  避免除以零。
- 若所有被選 client 皆無有效資料,該回合全域權重不更新(維持上一輪)。

## 驗證方式

無單元測試框架。依 `CLAUDE.md` 指引:

1. 設 `AVERAGING_MODEL = 2`,將 `NUM_ROUNDS_FL` 暫時調小(如 10)、
   `NUM_CLIENTS_PER_ROUND = [50]`、`PERCENTAGES = [0.5]` 做冒煙測試,確認:
   - 程式跑完不報錯,輸出 `PSO_SCAFFOLD_*` 檔案於
     `results_cicids_pso/num_classes_3_fnn/`。
   - `train_loss`、`eval_accuracy` 為有限值且大致隨回合下降/上升。
2. 確認 mode 0/1 行為未受影響(切回 `AVERAGING_MODEL = 1` 跑冒煙測試比對)。
3. 還原冒煙用的參數後,再跑完整 sweep。
