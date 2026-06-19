%% =====================================================================
%  Plot_PSO_CICIDS_FLchain.m
%  用你的 PSO + CIC-IDS2017 聯邦學習結果，結合 FLchain 區塊鏈延遲模擬
%  產生「時間軸上的準確率」圖
%  =====================================================================
close all
clear all
clc

%% =====================================================================
%  STEP 1: 設定區塊鏈網路參數
%  =====================================================================

% --- 聯邦學習配置（對應你的 PSO 訓練） ---
users = [50 100];                   % 你的 PSO 訓練使用了 K=50 和 K=100
partitions = [.1 .25 .5 .75 1];    % Υ: 每輪參與的客戶端比例

% --- 區塊鏈網路參數 ---
mu = 2.5;                           % 每個礦工的出塊速率 (blocks/sec)
M = 10;                             % 礦工數量
S_h = 200e3;                        % 區塊頭大小 (bits) = 200 KB

% --- 你的 PSO 模型大小 ---
% 你的 FNN: Dense(70→512→256→15) + Dropout
% 參數量 = 70*512+512 + 512*256+256 + 256*15+15 = 36352 + 131328 + 3855 = 171535
% transaction_size = 171535 * 2 / 1e6 ≈ 0.343 MB
% 如果你跑過程式碼，應該會看到 print 出來的值，可以替換下面的數字
S_t = 8 * 0.343e6;                  % PSO FNN 模型大小 (bits)
% ↑ 如果不確定，可改成 8 * 0.407e6 (原始 EMNIST FNN 的大小)

% --- 通訊參數 ---
sigma = 0.1e-4;                     % 每筆資料的計算時間 (sec/sample)
R_node = 1;                         % 客戶端到礦工的上行速率 (Mbps)
R_p2p = 5;                          % P2P 網路傳播速率 (Mbps)
average_local_dataset_length = 100; % 每個客戶端的本地資料量

% --- FL 訓練參數 ---
num_rounds = 200;

% --- 集中式訓練的上限準確率 ---
% 從你的 PSO 結果來看，收斂後約 ~0.97
% 你可以改成你實際集中式訓練的 accuracy
upper_bound_accuracy = 0.97;

%% =====================================================================
%  STEP 2: 計算區塊鏈延遲
%  =====================================================================

% 2.0 計算 block_size（每個區塊包含多少筆交易/模型更新）
block_size = ceil(users .* partitions');
% 結果是一個 5×2 矩陣:
%   Υ\K       50    100
%   0.10       5     10
%   0.25      13     25
%   0.50      25     50
%   0.75      38     75
%   1.00      50    100

% 2.1 計算最佳交易到達率 λ
for k = 1 : length(users)
    for i = 1 : length(partitions)
        lambda(i,k) = sqrt( users(k) / ( ((S_h + S_t * block_size(i,k)) / (R_node*1e6)) + ...
            (average_local_dataset_length * sigma) + (S_t / (R_node*1e6))) );
    end
end
lambda = round(lambda, 1);

% --- 2.2 同步模式 s-FLchain 的延遲（解析公式） ---
T_c = average_local_dataset_length * sigma;     % 本地計算時間
T_up = (S_h + S_t) / (R_node * 1e6);            % 模型上傳時間
T_bp_sync = (S_h + (S_t .* users)) / (R_p2p * 1e6); % 區塊傳播時間（同步：包含全部 K 個模型）
p_fork_sync = 1 - exp(-mu * (M-1) .* T_bp_sync);    % 分叉機率（Poisson 模型）

% 同步模式每輪迭代時間
T_iter_sync = T_c + T_up + (((1/mu) + T_bp_sync) ./ (1 - p_fork_sync));

% --- 2.3 非同步模式 a-FLchain 的延遲（解析近似） ---
% 注意：原始程式碼從排隊模擬器讀取延遲
% 因為你可能沒有排隊模擬器的輸出，這裡用解析近似公式
T_iter_async = zeros(length(partitions), length(users));
for i = 1 : length(users)
    for j = 1 : length(partitions)
        bs = block_size(j, i);
        l = lambda(j, i);

        % 區塊傳播時間（非同步：只包含 bs 個模型）
        T_bp = (S_h + (S_t * bs)) / (R_p2p * 1e6);

        % 分叉機率
        p_fork = 1 - exp(-mu * (M-1) * T_bp);

        % 排隊延遲的解析近似（M/M^b/1 排隊模型）
        % 平均等待時間 ≈ bs / (2 * lambda) + 1/mu
        if l > 0
            queue_delay_approx = bs / (2 * l) + 1/mu;
        else
            queue_delay_approx = 1/mu;
        end

        % 非同步迭代時間
        T_iter_async(j, i) = (queue_delay_approx + T_bp) * (1 / (1 - p_fork));
    end
end

% 合併結果（前4行是非同步，第5行是同步 Υ=1）
T = T_iter_async;
% 注意: 最後一行 (Υ=1) 在概念上等同於同步模式
% 你可以選擇用 T_iter_sync 替換最後一行:
% T(end, :) = T_iter_sync;

%% =====================================================================
%  STEP 3: 繪製 FL 延遲柱狀圖
%  =====================================================================

figure;
bar(T')
legend({'a-FLchain (\Upsilon=10%)', 'a-FLchain (\Upsilon=25%)', ...
    'a-FLchain (\Upsilon=50%)', 'a-FLchain (\Upsilon=75%)', 's-FLchain'})
xlabel('Num. users, K')
ylabel('FL round time (s)')
xticks(1:length(users))
xticklabels(users)
title('FLchain 每輪延遲 (PSO + CIC-IDS2017 FNN)')
set(gca, 'fontsize', 14)
grid on
grid minor

%% =====================================================================
%  STEP 4: 讀取你的 PSO accuracy 結果 & 繪製時間軸圖
%  =====================================================================

iteration_time_per_approach = T';

% --- 指向你的 PSO 輸出目錄（使用腳本位置自動推算路徑） ---
% 取得這個 .m 檔案自身的路徑，往上推到 "Code & Results"
script_dir = fileparts(mfilename('fullpath'));
% script_dir = .../Code & Results/Matlab code/simulation_scripts/2_flchain
project_root = fullfile(script_dir, '..', '..', '..'); % = .../Code & Results

% IID (num_classes_15 = 全部 15 類，類似 IID)
root_folder_iid = fullfile(project_root, 'OUTPUTS', 'output_tensorflow', 'results_cicids_pso', 'num_classes_15_fnn');
% Non-IID (num_classes_3 = 只有 3 類，類似 non-IID)
root_folder_noniid = fullfile(project_root, 'OUTPUTS', 'output_tensorflow', 'results_cicids_pso', 'num_classes_3_fnn');

% 驗證路徑是否正確（用 fopen 而非 exist，避免特殊字元問題）
test_file = fullfile(root_folder_iid, ['PSO_eval_accuracy_K' num2str(users(1)) '_' num2str(partitions(1)) '.txt']);
test_fid = fopen(test_file, 'r');
if test_fid ~= -1
    fclose(test_fid);
    disp(['[OK] 找到檔案: ' test_file]);
else
    disp(['[DEBUG] script_dir = ' script_dir]);
    disp(['[DEBUG] project_root = ' project_root]);
    error('[ERROR] 找不到檔案: %s\n請確認路徑是否正確', test_file);
end

% --- 繪製 IID 結果 ---
f = figure;
f.Position = [100 100 900 400];
sgtitle('PSO + CIC-IDS2017 on FLchain (IID, num\_classes=15)', 'fontsize', 16)

for k = 1 : length(users)
    results = [];
    for p = 1 : length(partitions)
        file_path = fullfile(root_folder_iid, ['PSO_eval_accuracy_K' ...
            num2str(users(k)) '_' num2str(partitions(p)) '.txt']);
        fid = fopen(file_path);
        if fid == -1
            warning('檔案不存在: %s', file_path);
            results = [results zeros(num_rounds, 1)];
            continue;
        end
        tline = fgetl(fid);
        B = [];
        while ischar(tline)
            A = textscan(tline, '%s', 'Delimiter', ' ');
            B = [B str2double(A{:})];
            tline = fgetl(fid);
        end
        results = [results B(1:num_rounds)];
        fclose(fid);
    end

    subplot(1, length(users), k)
    for k2 = 1 : length(partitions)
        % x 軸 = 輪數 × 每輪時間 = 實際秒數
        plot((1:num_rounds) .* iteration_time_per_approach(k, k2), ...
             results(1:num_rounds, k2), 'linewidth', 2.0)
        hold on
    end
    % 集中式上限
    plot((1:num_rounds) .* max(iteration_time_per_approach(k,:)), ...
        upper_bound_accuracy * ones(1, num_rounds), 'k--', 'linewidth', 2.0)
    grid on
    grid minor
    title(['K = ' num2str(users(k))])
    ylabel('Eval accuracy')
    xlabel('Time (s)')
    set(gca, 'fontsize', 14)
end
legend({'a-FLchain (10%)', 'a-FLchain (25%)', 'a-FLchain (50%)', ...
    'a-FLchain (75%)', 's-FLchain', 'Centr.'}, 'Location', 'southeast')

% --- 繪製 Non-IID 結果 ---
f2 = figure;
f2.Position = [100 100 900 400];
sgtitle('PSO + CIC-IDS2017 on FLchain (Non-IID, num\_classes=3)', 'fontsize', 16)

for k = 1 : length(users)
    results = [];
    for p = 1 : length(partitions)
        file_path = fullfile(root_folder_noniid, ['PSO_eval_accuracy_K' ...
            num2str(users(k)) '_' num2str(partitions(p)) '.txt']);
        fid = fopen(file_path);
        if fid == -1
            warning('檔案不存在: %s', file_path);
            results = [results zeros(num_rounds, 1)];
            continue;
        end
        tline = fgetl(fid);
        B = [];
        while ischar(tline)
            A = textscan(tline, '%s', 'Delimiter', ' ');
            B = [B str2double(A{:})];
            tline = fgetl(fid);
        end
        results = [results B(1:num_rounds)];
        fclose(fid);
    end

    subplot(1, length(users), k)
    for k2 = 1 : length(partitions)
        plot((1:num_rounds) .* iteration_time_per_approach(k, k2), ...
             results(1:num_rounds, k2), 'linewidth', 2.0)
        hold on
    end
    plot((1:num_rounds) .* max(iteration_time_per_approach(k,:)), ...
        upper_bound_accuracy * ones(1, num_rounds), 'k--', 'linewidth', 2.0)
    grid on
    grid minor
    title(['K = ' num2str(users(k))])
    ylabel('Eval accuracy')
    xlabel('Time (s)')
    set(gca, 'fontsize', 14)
end
legend({'a-FLchain (10%)', 'a-FLchain (25%)', 'a-FLchain (50%)', ...
    'a-FLchain (75%)', 's-FLchain', 'Centr.'}, 'Location', 'southeast')

%% =====================================================================
%  STEP 5: 印出區塊鏈模擬的關鍵數值
%  =====================================================================

disp('========================================')
disp('FLchain 區塊鏈延遲模擬結果')
disp('========================================')
disp(' ')
disp('--- 同步模式 (s-FLchain) ---')
for k = 1:length(users)
    fprintf('  K=%d: T_iter=%.4f sec, p_fork=%.4f\n', ...
        users(k), T_iter_sync(k), p_fork_sync(k));
end

disp(' ')
disp('--- 非同步模式 (a-FLchain) ---')
for k = 1:length(users)
    fprintf('  K=%d:\n', users(k));
    for j = 1:length(partitions)
        fprintf('    Υ=%.2f (bs=%d): T_iter=%.4f sec\n', ...
            partitions(j), block_size(j,k), T_iter_async(j,k));
    end
end

disp(' ')
disp('--- 模型資訊 ---')
fprintf('  模型大小 (S_t): %.3f MB (%.0f bits)\n', S_t/8/1e6, S_t);
fprintf('  區塊頭大小 (S_h): %.0f KB\n', S_h/1e3/8);
fprintf('  P2P 頻寬: %d Mbps\n', R_p2p);
fprintf('  礦工數量: %d, 出塊速率: %.1f blocks/sec\n', M, mu);
