# SCAFFOLD 聚合模式 (AVERAGING_MODEL = 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `federated_CICIDS_PSO.py` 新增手動實作的 SCAFFOLD 聚合演算法,透過 `AVERAGING_MODEL = 2` 切換,與 FedAvg(0)、FedProx(1)並列,共用相同的 PSO 選擇與 `fed_evaluation` 評估流程。

**Architecture:** 新增 `ScaffoldTrainer` 類別(Keras + `tf.GradientTape` 手動 local loop,含 `−c_i + c` 控制變數校正),維護全域模型 `x`、全域控制變數 `c` 與每個 client 的 `c_i`。主訓練迴圈在 6 個接觸點加 `AVERAGING_MODEL == 2` 分支,mode 0/1 完全不動。輸出檔名以 `PSO_SCAFFOLD_` 前綴區分。

**Tech Stack:** Python, TensorFlow 2.14.1, tensorflow_federated 0.84.0, NumPy。conda 環境 `fl_chain`。

## Global Constraints

- 目標檔案唯一:`Code & Results/TensorFlow code/federated_CICIDS_PSO.py`。設計 spec:`docs/superpowers/specs/2026-08-03-scaffold-averaging-mode-design.md`。
- 4-space 縮排;`snake_case`;設定常數大寫置於檔案頂端;註解中英混用,僅在 PSO/演算法邏輯非顯而易見處註解(見 `AGENTS.md`/`CLAUDE.md`)。
- **mode 0/1(FedAvg/FedProx)行為必須完全不變** — 所有新邏輯以 `if AVERAGING_MODEL == 2` 分支隔離,不改動既有分支的程式碼路徑。
- SCAFFOLD 採 **Option II** 控制變數、**簡單平均**(非 example-weighted)聚合、**N = `len(subset_ix)`**(候選池大小)。控制變數只作用於 trainable 變數;non-trainable(BatchNorm 統計)以 FedAvg 式簡單平均聚合。
- 執行環境:`conda activate fl_chain` 後於 `Code & Results/TensorFlow code/` 目錄執行。
- 無單元測試框架。驗證方式:`python -m py_compile` 語法檢查 + 縮短參數的冒煙訓練(資料集已就位於 `Code & Results/Data/CIC-IDS2017/MachineLearningCVE/`)。
- 提交訊息用簡短祈使句,結尾附 `Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>`。目前分支 `feature/scaffold-averaging-mode`。

---

### Task 1: 新增 `ScaffoldTrainer` 類別與設定/builder 佈線

**Files:**
- Modify: `Code & Results/TensorFlow code/federated_CICIDS_PSO.py:36`(更新 `AVERAGING_MODEL` 註解)
- Modify: `Code & Results/TensorFlow code/federated_CICIDS_PSO.py:553`(在 `PSOClientSelector` 之後、`# 2. LOAD DATA` 區塊之前插入類別)
- Modify: `Code & Results/TensorFlow code/federated_CICIDS_PSO.py:609-621`(builder 區塊加 mode 2 分支)

**Interfaces:**
- Consumes: 既有全域 `create_keras_model()`、`NUM_FEATURES`、`NUM_CLASSES`、`tff`、`tf`、`np`。
- Produces:
  - `class ScaffoldTrainer(candidate_client_ids, lr_client, lr_server)`
  - `ScaffoldTrainer.next(selected_ids, train_datasets) -> float`(回傳本回合平均 train loss)
  - `ScaffoldTrainer.get_model_weights() -> tff.learning.models.ModelWeights`

- [ ] **Step 1: 更新第 36 行 `AVERAGING_MODEL` 的行內註解**

把:
```python
AVERAGING_MODEL = 1  # 0: 'fed_avg', 1: 'fed_prox'
```
改為:
```python
AVERAGING_MODEL = 1  # 0: 'fed_avg', 1: 'fed_prox', 2: 'scaffold'
```

- [ ] **Step 2: 在第 553 行(`PSOClientSelector` class 定義結尾之後)插入 `ScaffoldTrainer` 類別**

插入點:緊接 `PSOClientSelector.select_clients` 的 `return selected_client_ids` 之後、`# ====...\n# 2. LOAD DATA` 註解區塊之前。插入以下完整程式碼:

```python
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
```

- [ ] **Step 3: 在 builder 區塊(現第 609-621 行)加入 mode 2 分支**

把:
```python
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
else:
    print("Unknown averaging model: {}".format(AVERAGING_MODEL))
```
改為(在 `elif AVERAGING_MODEL == 1` 之後、`else` 之前插入 mode 2 分支):
```python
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
```

- [ ] **Step 4: 語法檢查**

Run:
```bash
cd "Code & Results/TensorFlow code" && python -m py_compile federated_CICIDS_PSO.py && echo COMPILE_OK
```
Expected: 印出 `COMPILE_OK`,無 SyntaxError。(此步驟只需系統 python,不需 conda 環境即可驗證語法。)

- [ ] **Step 5: 提交**

```bash
cd "/home/ethan/psoids"
git add "Code & Results/TensorFlow code/federated_CICIDS_PSO.py"
git commit -m "Add ScaffoldTrainer class and AVERAGING_MODEL=2 builder branch

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 2: 主訓練迴圈整合 6 個接觸點與 `pso_tag` 命名

**Files:**
- Modify: `Code & Results/TensorFlow code/federated_CICIDS_PSO.py:692`(每 run 初始化)
- Modify: `Code & Results/TensorFlow code/federated_CICIDS_PSO.py:715-726`(跑一輪 + train_loss)
- Modify: `Code & Results/TensorFlow code/federated_CICIDS_PSO.py:731`(取權重供評估)
- Modify: `Code & Results/TensorFlow code/federated_CICIDS_PSO.py:781`(最終模型取權重)
- Modify: `Code & Results/TensorFlow code/federated_CICIDS_PSO.py:792`(`pso_tag` 命名)

**Interfaces:**
- Consumes(來自 Task 1):`ScaffoldTrainer(candidate_client_ids, lr_client, lr_server)`、`.next(selected_ids, train_datasets) -> float`、`.get_model_weights() -> tff.learning.models.ModelWeights`;既有全域 `subset_ix`、`LEARNING_RATE_CLIENT`、`LEARNING_RATE_SERVER`、`training_ixs`、`train_datasets`、`state`。
- Produces:迴圈內新增區域變數 `scaffold_trainer`(僅 mode 2);`train_loss` 陣列語意不變。

- [ ] **Step 1: 每 run 初始化(現第 692 行 `state = iterative_process.initialize()`)加分支**

把:
```python
        # Initialize the server state
        state = iterative_process.initialize()
```
改為:
```python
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
```

- [ ] **Step 2: 跑一輪 + train_loss(現第 715-726 行)加分支**

把:
```python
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
```
改為:
```python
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
```

- [ ] **Step 3: 取權重供評估(現第 731 行)加分支**

把:
```python
            weights = iterative_process.get_model_weights(state)
```
改為:
```python
            if AVERAGING_MODEL == 2:
                weights = scaffold_trainer.get_model_weights()
            else:
                weights = iterative_process.get_model_weights(state)
```

- [ ] **Step 4: 最終模型取權重(現第 781 行)加分支**

把:
```python
        model_weights = iterative_process.get_model_weights(state)
        model_weights.assign_weights_to(final_model)
```
改為:
```python
        if AVERAGING_MODEL == 2:
            model_weights = scaffold_trainer.get_model_weights()
        else:
            model_weights = iterative_process.get_model_weights(state)
        model_weights.assign_weights_to(final_model)
```

- [ ] **Step 5: `pso_tag` 命名(現第 792 行)改三分支**

把:
```python
        pso_tag = f'PSO_FedProx_mu{PROXIMAL_MU}_' if AVERAGING_MODEL == 1 else 'PSO_'
```
改為:
```python
        if AVERAGING_MODEL == 1:
            pso_tag = f'PSO_FedProx_mu{PROXIMAL_MU}_'
        elif AVERAGING_MODEL == 2:
            pso_tag = 'PSO_SCAFFOLD_'
        else:
            pso_tag = 'PSO_'
```

- [ ] **Step 6: 語法檢查**

Run:
```bash
cd "Code & Results/TensorFlow code" && python -m py_compile federated_CICIDS_PSO.py && echo COMPILE_OK
```
Expected: 印出 `COMPILE_OK`,無 SyntaxError。

- [ ] **Step 7: 提交**

```bash
cd "/home/ethan/psoids"
git add "Code & Results/TensorFlow code/federated_CICIDS_PSO.py"
git commit -m "Wire SCAFFOLD path into training loop and output naming

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

### Task 3: 冒煙訓練驗證(mode 2 與 mode 0/1 迴歸)

**Files:**
- 臨時修改後還原:`Code & Results/TensorFlow code/federated_CICIDS_PSO.py`(僅為縮短冒煙參數,驗證後 `git checkout` 還原)
- Create(臨時):`/tmp/claude-1000/-home-ethan-psoids/b3347403-9dc2-4111-9f5d-070c0b33d696/scratchpad/scaffold_smoke.py`(驗證輸出檔為有限值)

**Interfaces:**
- Consumes:Task 1/2 完成後的 `federated_CICIDS_PSO.py`;已就位的資料集。
- Produces:確認 `PSO_SCAFFOLD_*.txt` 輸出於 `../OUTPUTS/output_tensorflow/results_cicids_pso/num_classes_3_fnn/`,且指標為有限值。

- [ ] **Step 1: 建立縮短參數的冒煙副本(不改動原檔的預設值)**

用環境變數覆寫的方式避免手改常數。在 `federated_CICIDS_PSO.py` 檔案頂端常數區**臨時**改動下列三個值(此為驗證用,Step 6 會還原):
- `NUM_ROUNDS_FL = 200` → `NUM_ROUNDS_FL = 8`
- `NUM_CLIENTS_PER_ROUND = [50,100]` → `NUM_CLIENTS_PER_ROUND = [50]`
- `PERCENTAGES = [0.1, 0.25, 0.5, 0.75, 1]` → `PERCENTAGES = [0.5]`
- `AVERAGING_MODEL = 1` → `AVERAGING_MODEL = 2`

- [ ] **Step 2: 執行 SCAFFOLD 冒煙訓練**

Run:
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fl_chain && \
cd "Code & Results/TensorFlow code" && \
python federated_CICIDS_PSO.py 2>&1 | tail -40
```
Expected: 執行完成無 Traceback;log 出現 `[PSO] Final gbest fitness:` 與 `SAVED to`;`train_loss` 相關流程無 NaN 崩潰。

- [ ] **Step 3: 撰寫輸出檢查腳本**

寫入 `/tmp/claude-1000/-home-ethan-psoids/b3347403-9dc2-4111-9f5d-070c0b33d696/scratchpad/scaffold_smoke.py`:
```python
import numpy as np, os, glob, sys

base = os.path.join(
    "Code & Results", "OUTPUTS", "output_tensorflow",
    "results_cicids_pso", "num_classes_3_fnn")
files = glob.glob(os.path.join(base, "PSO_SCAFFOLD_*_K50_0.5.txt"))
assert files, f"找不到 PSO_SCAFFOLD_* 輸出於 {base}"
ok = True
for f in sorted(files):
    data = np.loadtxt(f)
    finite = np.all(np.isfinite(data))
    print(f"{os.path.basename(f):50s} shape={np.shape(data)} finite={finite} "
          f"min={np.nanmin(data):.4f} max={np.nanmax(data):.4f}")
    ok = ok and finite
# eval_accuracy 應在 [0,1]
acc_f = os.path.join(base, "PSO_SCAFFOLD_eval_accuracy_K50_0.5.txt")
acc = np.loadtxt(acc_f)
assert np.all((acc >= 0) & (acc <= 1)), "eval_accuracy 超出 [0,1]"
print("\nALL_FINITE" if ok else "\nHAS_NONFINITE")
sys.exit(0 if ok else 1)
```

- [ ] **Step 4: 執行輸出檢查**

Run:
```bash
cd "/home/ethan/psoids" && python "/tmp/claude-1000/-home-ethan-psoids/b3347403-9dc2-4111-9f5d-070c0b33d696/scratchpad/scaffold_smoke.py"
```
Expected: 列出各 `PSO_SCAFFOLD_*` 檔的 shape 與範圍,結尾印 `ALL_FINITE`,離開碼 0。`eval_accuracy` 落在 [0,1]。

- [ ] **Step 5: mode 0/1 迴歸冒煙(確認未破壞既有路徑)**

把 Step 1 臨時改動中的 `AVERAGING_MODEL = 2` 改回 `AVERAGING_MODEL = 1`(其餘縮短參數保留),再執行:
```bash
source ~/miniconda3/etc/profile.d/conda.sh && conda activate fl_chain && \
cd "Code & Results/TensorFlow code" && \
python federated_CICIDS_PSO.py 2>&1 | tail -20
```
Expected: 執行完成無 Traceback,輸出 `PSO_FedProx_mu0.1_*_K50_0.5.txt`,證明 mode 1 路徑未受影響。

- [ ] **Step 6: 還原臨時參數改動**

Run:
```bash
cd "/home/ethan/psoids" && git checkout -- "Code & Results/TensorFlow code/federated_CICIDS_PSO.py" && \
grep -n "NUM_ROUNDS_FL = \|AVERAGING_MODEL = \|NUM_CLIENTS_PER_ROUND = \|PERCENTAGES = " "Code & Results/TensorFlow code/federated_CICIDS_PSO.py" | head
```
Expected: `NUM_ROUNDS_FL = 200`、`AVERAGING_MODEL = 1`、`NUM_CLIENTS_PER_ROUND = [50,100]`、`PERCENTAGES = [0.1, 0.25, 0.5, 0.75, 1]` 全數還原(即 Task 1/2 的功能性改動保留,僅冒煙用的參數被還原)。

- [ ] **Step 7: 清理冒煙產生的輸出檔(可選)**

冒煙產生的 `_K50_0.5.txt` / `.keras` / 收斂圖為 8-round 的暫時結果,若不想污染正式結果,刪除之:
```bash
cd "/home/ethan/psoids/Code & Results/OUTPUTS/output_tensorflow/results_cicids_pso/num_classes_3_fnn" && \
ls PSO_SCAFFOLD_*_K50_0.5.txt 2>/dev/null
```
確認清單後,若確定要刪再手動移除(此步驟預設不自動刪,交由使用者決定)。

---

## Self-Review

**1. Spec coverage:**
- SCAFFOLD Option II 演算法(client 校正、c_i 更新、server 聚合) → Task 1 Step 2 `ScaffoldTrainer.next`。✅
- 簡單平均聚合、N=候選池大小 → Task 1 Step 2(`mean(...)`、`num_candidates`)。✅
- 控制變數僅 trainable、non-trainable FedAvg 平均 → Task 1 Step 2(trainable/non_trainable 分開處理)。✅
- `AVERAGING_MODEL` 註解更新 → Task 1 Step 1。✅
- builder 分支 → Task 1 Step 3。✅
- 6 個迴圈接觸點(init/next/train_loss/eval 權重/最終權重) → Task 2 Steps 1-4。✅(spec 表列 5 列,其中「取權重」出現在評估與最終存檔兩處,合計 6 個實際接觸點,皆涵蓋。)
- `pso_tag = PSO_SCAFFOLD_` → Task 2 Step 5。✅
- 共用 `fed_evaluation` 評估 → `get_model_weights()` 回傳 `ModelWeights`(Task 1 Step 2),評估區塊本身不改。✅
- 錯誤處理(K=0 跳過、全無資料還原、NaN 回 0) → Task 1 Step 2(`if k == 0: continue`、`if n_effective == 0`、`np.isfinite`)。✅
- 驗證(冒煙 + mode 0/1 迴歸) → Task 3。✅

**2. Placeholder scan:** 無 TBD/TODO;所有程式碼步驟含完整程式碼;所有指令含預期輸出。✅

**3. Type consistency:** `ScaffoldTrainer(candidate_client_ids, lr_client, lr_server)`、`.next(selected_ids, train_datasets) -> float`、`.get_model_weights() -> tff.learning.models.ModelWeights` 在 Task 1 定義、Task 2 消費,名稱與簽章一致。`self.c`(全域控制變數)、`self.client_c`(dict)、`self.num_candidates`(N)命名前後一致。✅
