%% Plot CIC-IDS2017 Federated Learning Results
% 此腳本用於繪製 CIC-IDS2017 資料集的聯邦學習訓練結果
% 改編自 PART_1_ORIGINAL_LOSS_ACCURACY.m

close all
clear all
clc

%% 參數設定 - CIC-IDS2017
users = [50 100];                    % 客戶端數量 K
partitions = [.1 .25 .5 .75 1];      % 參與率 C
num_rounds = 100;                    % 訓練輪數

% 結果資料夾路徑 (相對於 Matlab code 目錄)
root_folder = '../OUTPUTS/output_tensorflow/results_cicids/num_classes_15_fnn';

% 圖表樣式設定
line_styles = {'-', '--', ':', '-.', '-'};
colors = lines(5);  % MATLAB 預設顏色
legend_labels = {'C=10%', 'C=25%', 'C=50%', 'C=75%', 'C=100%'};

%% ==================== EVAL ACCURACY ====================
f1 = figure('Name', 'CIC-IDS2017 Eval Accuracy', 'Position', [100 100 1200 400]);

results_eval_acc = cell(1, length(users));

for k = 1:length(users)
    results = [];
    for p = 1:length(partitions)
        file_path = [root_folder '/eval_accuracy_K' ...
            num2str(users(k)) '_' num2str(partitions(p)) '.txt'];
        
        % 讀取檔案
        fid = fopen(file_path);
        if fid == -1
            warning(['檔案不存在: ' file_path]);
            continue;
        end
        tline = fgetl(fid);
        B = [];
        while ischar(tline)
            A = textscan(tline, '%s', 'Delimiter', ' ');
            B = [B str2double(A{:})];
            tline = fgetl(fid);
        end
        results = [results B'];
        fclose(fid);
    end
    results_eval_acc{k} = results;
    
    % 繪製子圖
    subplot(1, length(users), k)
    for p = 1:size(results, 2)
        plot(1:num_rounds, results(:, p), 'LineWidth', 2.0, ...
            'LineStyle', line_styles{p}, 'Color', colors(p,:))
        hold on
    end
    grid on
    grid minor
    title(['K = ' num2str(users(k)) ' Clients'], 'FontSize', 14)
    ylabel('Eval Accuracy', 'FontSize', 12)
    xlabel('Communication Rounds', 'FontSize', 12)
    set(gca, 'FontSize', 12)
    ylim([0 1])
end
legend(legend_labels, 'Location', 'southeast')
sgtitle('CIC-IDS2017 Federated Learning - Evaluation Accuracy', 'FontSize', 16)

%% ==================== TEST ACCURACY ====================
f2 = figure('Name', 'CIC-IDS2017 Test Accuracy', 'Position', [100 150 1200 400]);

results_test_acc = cell(1, length(users));

for k = 1:length(users)
    results = [];
    for p = 1:length(partitions)
        file_path = [root_folder '/test_accuracy_K' ...
            num2str(users(k)) '_' num2str(partitions(p)) '.txt'];
        
        fid = fopen(file_path);
        if fid == -1
            warning(['檔案不存在: ' file_path]);
            continue;
        end
        tline = fgetl(fid);
        B = [];
        while ischar(tline)
            A = textscan(tline, '%s', 'Delimiter', ' ');
            B = [B str2double(A{:})];
            tline = fgetl(fid);
        end
        results = [results B'];
        fclose(fid);
    end
    results_test_acc{k} = results;
    
    subplot(1, length(users), k)
    for p = 1:size(results, 2)
        plot(1:num_rounds, results(:, p), 'LineWidth', 2.0, ...
            'LineStyle', line_styles{p}, 'Color', colors(p,:))
        hold on
    end
    grid on
    grid minor
    title(['K = ' num2str(users(k)) ' Clients'], 'FontSize', 14)
    ylabel('Test Accuracy', 'FontSize', 12)
    xlabel('Communication Rounds', 'FontSize', 12)
    set(gca, 'FontSize', 12)
    ylim([0 1])
end
legend(legend_labels, 'Location', 'southeast')
sgtitle('CIC-IDS2017 Federated Learning - Test Accuracy', 'FontSize', 16)

%% ==================== TRAIN LOSS ====================
f3 = figure('Name', 'CIC-IDS2017 Train Loss', 'Position', [100 200 1200 400]);

results_train_loss = cell(1, length(users));

for k = 1:length(users)
    results = [];
    for p = 1:length(partitions)
        file_path = [root_folder '/train_loss_K' ...
            num2str(users(k)) '_' num2str(partitions(p)) '.txt'];
        
        fid = fopen(file_path);
        if fid == -1
            warning(['檔案不存在: ' file_path]);
            continue;
        end
        tline = fgetl(fid);
        B = [];
        while ischar(tline)
            A = textscan(tline, '%s', 'Delimiter', ' ');
            B = [B str2double(A{:})];
            tline = fgetl(fid);
        end
        results = [results B'];
        fclose(fid);
    end
    results_train_loss{k} = results;
    
    subplot(1, length(users), k)
    for p = 1:size(results, 2)
        plot(1:num_rounds, results(:, p), 'LineWidth', 2.0, ...
            'LineStyle', line_styles{p}, 'Color', colors(p,:))
        hold on
    end
    grid on
    grid minor
    title(['K = ' num2str(users(k)) ' Clients'], 'FontSize', 14)
    ylabel('Train Loss', 'FontSize', 12)
    xlabel('Communication Rounds', 'FontSize', 12)
    set(gca, 'FontSize', 12)
end
legend(legend_labels, 'Location', 'northeast')
sgtitle('CIC-IDS2017 Federated Learning - Training Loss', 'FontSize', 16)

%% ==================== EVAL LOSS ====================
f4 = figure('Name', 'CIC-IDS2017 Eval Loss', 'Position', [100 250 1200 400]);

for k = 1:length(users)
    results = [];
    for p = 1:length(partitions)
        file_path = [root_folder '/eval_loss_K' ...
            num2str(users(k)) '_' num2str(partitions(p)) '.txt'];
        
        fid = fopen(file_path);
        if fid == -1
            warning(['檔案不存在: ' file_path]);
            continue;
        end
        tline = fgetl(fid);
        B = [];
        while ischar(tline)
            A = textscan(tline, '%s', 'Delimiter', ' ');
            B = [B str2double(A{:})];
            tline = fgetl(fid);
        end
        results = [results B'];
        fclose(fid);
    end
    
    subplot(1, length(users), k)
    for p = 1:size(results, 2)
        plot(1:num_rounds, results(:, p), 'LineWidth', 2.0, ...
            'LineStyle', line_styles{p}, 'Color', colors(p,:))
        hold on
    end
    grid on
    grid minor
    title(['K = ' num2str(users(k)) ' Clients'], 'FontSize', 14)
    ylabel('Eval Loss', 'FontSize', 12)
    xlabel('Communication Rounds', 'FontSize', 12)
    set(gca, 'FontSize', 12)
end
legend(legend_labels, 'Location', 'northeast')
sgtitle('CIC-IDS2017 Federated Learning - Evaluation Loss', 'FontSize', 16)

%% ==================== 長條圖: 最後 50 輪平均準確率 ====================
f5 = figure('Name', 'CIC-IDS2017 Mean Accuracy (Last 50 Rounds)', 'Position', [100 300 800 500]);

% 計算最後 50 輪的平均準確率
last_rounds = 50;
start_round = num_rounds - last_rounds + 1;

mean_eval_acc = zeros(length(users), length(partitions));
std_eval_acc = zeros(length(users), length(partitions));

for k = 1:length(users)
    for p = 1:length(partitions)
        if size(results_eval_acc{k}, 1) >= num_rounds && size(results_eval_acc{k}, 2) >= p
            mean_eval_acc(k, p) = mean(results_eval_acc{k}(start_round:num_rounds, p));
            std_eval_acc(k, p) = std(results_eval_acc{k}(start_round:num_rounds, p));
        end
    end
end

% 繪製長條圖
bar_handle = bar(mean_eval_acc);
hold on

% 添加誤差線
ngroups = size(mean_eval_acc, 1);
nbars = size(mean_eval_acc, 2);
groupwidth = min(0.8, nbars/(nbars + 1.5));
for i = 1:nbars
    x = (1:ngroups) - groupwidth/2 + (2*i-1) * groupwidth / (2*nbars);
    errorbar(x, mean_eval_acc(:,i), std_eval_acc(:,i), 'k.', 'LineWidth', 1);
end

grid on
grid minor
ylabel('Mean Eval Accuracy (Last 50 Rounds)', 'FontSize', 12)
xlabel('Number of Clients, K', 'FontSize', 12)
set(gca, 'XTickLabel', users, 'FontSize', 12)
legend(legend_labels, 'Location', 'southeast')
title('CIC-IDS2017: Mean Accuracy Comparison', 'FontSize', 14)

%% ==================== 迭代時間分析 ====================
f6 = figure('Name', 'CIC-IDS2017 Iteration Time', 'Position', [100 350 1200 400]);

for k = 1:length(users)
    results = [];
    for p = 1:length(partitions)
        file_path = [root_folder '/iteration_time_K' ...
            num2str(users(k)) '_' num2str(partitions(p)) '.txt'];
        
        fid = fopen(file_path);
        if fid == -1
            warning(['檔案不存在: ' file_path]);
            continue;
        end
        tline = fgetl(fid);
        B = [];
        while ischar(tline)
            A = textscan(tline, '%s', 'Delimiter', ' ');
            B = [B str2double(A{:})];
            tline = fgetl(fid);
        end
        results = [results B'];
        fclose(fid);
    end
    
    subplot(1, length(users), k)
    for p = 1:size(results, 2)
        plot(1:num_rounds, results(:, p), 'LineWidth', 2.0, ...
            'LineStyle', line_styles{p}, 'Color', colors(p,:))
        hold on
    end
    grid on
    grid minor
    title(['K = ' num2str(users(k)) ' Clients'], 'FontSize', 14)
    ylabel('Iteration Time (s)', 'FontSize', 12)
    xlabel('Communication Rounds', 'FontSize', 12)
    set(gca, 'FontSize', 12)
end
legend(legend_labels, 'Location', 'northeast')
sgtitle('CIC-IDS2017 Federated Learning - Iteration Time per Round', 'FontSize', 16)

%% ==================== 儲存圖表 ====================
% 取消註解以下程式碼來儲存圖表

% figures_dir = 'figures/';
% if ~exist(figures_dir, 'dir')
%     mkdir(figures_dir);
% end
% 
% saveas(f1, [figures_dir 'cicids_eval_accuracy.png']);
% saveas(f2, [figures_dir 'cicids_test_accuracy.png']);
% saveas(f3, [figures_dir 'cicids_train_loss.png']);
% saveas(f4, [figures_dir 'cicids_eval_loss.png']);
% saveas(f5, [figures_dir 'cicids_mean_accuracy_bar.png']);
% saveas(f6, [figures_dir 'cicids_iteration_time.png']);

disp('============================================')
disp('CIC-IDS2017 繪圖完成!')
disp('============================================')
disp(['客戶端數量 K: ' num2str(users)])
disp(['參與率 C: ' num2str(partitions)])
disp(['訓練輪數: ' num2str(num_rounds)])
disp('============================================')
