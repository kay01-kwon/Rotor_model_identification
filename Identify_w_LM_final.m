%% 1. Setup & Data Loading (Step Up & Down)
clear; clc; close all;

% --- [사용자 설정] ---
% 1. 분석할 폴더 목록
folder_list = {'low_small','low_mid', 'low_large',...
    'mid_small','mid_mid','mid_large',...
    'high_small', 'high_mid','high_large'};

% folder_list = {'low_small', 'mid_small','high_small'};

% folder_list = {'low_mid', 'mid_mid', 'high_mid'};

% folder_list = {'low_large','mid_large'}

% folder_list = {'high_large'}

% 2. EPOS4 설정 최대 가속도
MAX_ACCEL_EPOS = 15000;

% ---------------------
data_list = {}; 
fprintf('Loading datasets (Searching for both Up & Down steps)...\n');

for i = 1:length(folder_list)
    folder_name = folder_list{i};
    try
        % Up/Down 모두 추출하는 함수 호출
        extracted_datasets = load_process_data_both(folder_name);
        
        for k = 1:length(extracted_datasets)
            data = extracted_datasets{k};
            data_list{end+1} = data;
            
            if data.u_cmd > data.y_meas(1)
                type_str = 'Step UP  ';
            else
                type_str = 'Step DOWN';
            end
            fprintf('  [%d-%d] Loaded %s: %s (%.0f -> %.0f RPM)\n', ...
                i, k, folder_name, type_str, data.y_meas(1), data.u_cmd);
        end
    catch ME
        fprintf('  [!] Failed to load %s: %s\n', folder_name, ME.message);
    end
end

if isempty(data_list)
    error('No data loaded. Check folder names.');
end


%% 2. Joint Levenberg-Marquardt Optimization
curr_params = [1.0, 0.0, 100.0]; 
% curr_params = [0.05, 0.001, 120];
lambda = 0.01; 
max_iter = 100;

fprintf('\nJoint Optimization Start (Datasets: %d)\n', length(data_list));
fprintf('------------------------------------------------------------\n');
fprintf('%-5s | %-12s | %-10s | %s\n', 'Iter', 'Total Cost', 'Lambda', 'Status');

[r_total, J_total, curr_cost, success] = run_multi_simulation(curr_params, data_list, MAX_ACCEL_EPOS);

history_cost = [];

for iter = 1:max_iter
    history_cost(end+1) = curr_cost;
    
    H = J_total' * J_total;
    g = J_total' * r_total;
    A = H + lambda * diag(diag(H));
    
    try
        delta = A \ g;
    catch
        lambda = lambda * 10;
        fprintf('%-5d | Singular Matrix -> Lambda Increased\n', iter);
        continue;
    end
    
    cand = curr_params + delta';
    cand = max(cand, [0.005, 0.0, 10.0]); % 하한선 제약
    
    [r_new, J_new, cost_new, succ] = run_multi_simulation(cand, data_list, MAX_ACCEL_EPOS);
    
    if succ && (cost_new < curr_cost)
        fprintf('%-5d | %-12.4f | %-10.5f | Accept\n', iter, cost_new, lambda);
        curr_params = cand;
        curr_cost = cost_new;
        r_total = r_new; J_total = J_new;
        lambda = lambda / 10.0;
        
        if norm(delta) < 1e-4 * norm(curr_params), fprintf('Converged.\n'); break; end
    else
        fprintf('%-5d | %-12.4f | %-10.5f | Reject\n', iter, curr_cost, lambda);
        lambda = lambda * 10.0;
        if lambda > 1e10, break; end
    end
end

fprintf('------------------------------------------------------------\n');
fprintf('Final Params: p1=%.4f, p2=%.4f, p3=%.4f\n', curr_params(1), curr_params(2), curr_params(3));


%% 3. Plotting Results (Time Domain)
figure('Color', 'w', 'Position', [50 100 1200 800]);
num_plots = length(data_list);
rows = ceil(num_plots / 2);

for i = 1:num_plots
    subplot(rows, 2, i);
    data = data_list{i};
    
    [~, Y_final] = ode45(@(t, y) augmented_ode(t, y, curr_params, data.u_cmd, MAX_ACCEL_EPOS), ...
                         data.t, [data.y_meas(1); 0; zeros(6,1)]);
    
    plot(data.t, data.y_meas, 'k.', 'MarkerSize', 5); hold on;
    plot(data.t, Y_final(:,1), 'r-', 'LineWidth', 2);
    yline(data.u_cmd, 'b--', 'Cmd');
    
    if data.u_cmd > data.y_meas(1), dir_str='UP'; else, dir_str='DOWN'; end
    title(sprintf('Data %d (%s): Target %.0f', i, dir_str, data.u_cmd));
    grid on;
end


%% 4. [추가됨] Residual Analysis (Histogram)
% 최적화된 파라미터로 최종 잔차 계산
[r_final, ~, ~, ~] = run_multi_simulation(curr_params, data_list, MAX_ACCEL_EPOS);

% 통계치
mu = mean(r_final);
sigma = std(r_final);

figure('Color', 'w', 'Position', [150 150 800 500]);

% 4-1. 히스토그램
h = histogram(r_final, 60, 'Normalization', 'pdf');
h.FaceColor = [0.2 0.6 0.8]; 
h.EdgeColor = 'w';
hold on;

% 4-2. 정규분포 곡선 (Gaussian Fit)
x_range = linspace(min(r_final), max(r_final), 200);
y_norm = normpdf(x_range, mu, sigma);
plot(x_range, y_norm, 'r-', 'LineWidth', 2.5);

% 4-3. 평균선 및 텍스트
xline(mu, 'k--', 'LineWidth', 1.5);
title_str = sprintf('Residual Analysis (Mean: %.2f RPM, Std: %.2f RPM)', mu, sigma);
title(title_str, 'FontSize', 14);
xlabel('Residual Error (RPM)'); ylabel('Probability Density');
legend('Residuals', 'Gaussian Fit', 'Mean Bias');
grid on;

% 해석 출력
fprintf('\n=== 잔차 분석 결과 ===\n');
fprintf('Mean Error (Bias): %.4f RPM (0에 가까울수록 좋음)\n', mu);
fprintf('Std Dev (Noise):   %.4f RPM (모델이 설명 못한 변동성)\n',sigma);


%% ---------------- Local Functions ----------------

% 1. Multi-Dataset Simulation
function [r_total, J_total, cost_total, success] = run_multi_simulation(params, data_list, max_accel)
    r_total = []; J_total = []; cost_total = 0;
    for i = 1:length(data_list)
        data = data_list{i};
        y0 = [data.y_meas(1); 0; zeros(6, 1)];
        try
            [~, Y] = ode45(@(t, y) augmented_ode(t, y, params, data.u_cmd, max_accel), data.t, y0);
            r = data.y_meas - Y(:, 1);
            J = Y(:, [3, 5, 7]);
            r_total = [r_total; r]; J_total = [J_total; J];
            cost_total = cost_total + 0.5 * sum(r.^2);
        catch
            success = false; r_total=[]; J_total=[]; cost_total=inf; return;
        end
    end
    success = true;
end

% 2. Augmented ODE (감속 포함 물리식 적용)
function dY = augmented_ode(t, Y, params, u_cmd_val, max_accel)
    w = Y(1); w_dot = Y(2);
    S = reshape(Y(3:end), 2, 3);
    p1 = params(1); p2 = params(2); p3 = params(3);
    
    jerk_phys = -(p1 + p2*w)*w_dot + p3*(u_cmd_val - w);
    
    is_saturated = false;
    if (w_dot >= max_accel) && (jerk_phys > 0)
        w_dot_eff = max_accel; jerk_eff = 0; is_saturated = true;
    elseif (w_dot <= -max_accel) && (jerk_phys < 0)
        w_dot_eff = -max_accel; jerk_eff = 0; is_saturated = true;
    else
        w_dot_eff = w_dot; jerk_eff = jerk_phys;
    end
    
    if is_saturated
        Jx = zeros(2, 2);
        Jx(1, 2) = 1; 
        Jtheta = zeros(2, 3);
    else
        Jx = [0, 1; (-p2*w_dot - p3), -(p1 + p2*w)];
        Jtheta = [0, 0, 0; -w_dot, -w*w_dot, (u_cmd_val - w)];
    end
    
    dS = Jx * S + Jtheta;
    dY = [w_dot_eff; jerk_eff; dS(:)];
end

% 3. Data Loader (Up/Down Both)
function extracted_data = load_process_data_both(folder_name)
    file_name_actual = fullfile(folder_name, 'uav_actual_rpm.csv');
    file_name_broadcast = fullfile(folder_name, 'uav_broadcast.csv');
    
    actual_rpm = readtable(file_name_actual);
    broadcast_rpm = readtable(file_name_broadcast);
    
    t0 = actual_rpm.bag_timestamp(1);
    actual_rpm.time = double(actual_rpm.bag_timestamp - t0) * 1e-9;
    broadcast_rpm.time = double(broadcast_rpm.bag_timestamp - t0) * 1e-9;
    
    cmd_high = max(broadcast_rpm.rpm);
    cmd_low = min(broadcast_rpm.rpm);
    
    extracted_data = {}; 
    
    % Step Up
    idx_up = 0;
    for i = 2:height(broadcast_rpm)
        if broadcast_rpm.rpm(i-1) == cmd_low && broadcast_rpm.rpm(i) == cmd_high
            idx_up = i; break;
        end
    end
    if idx_up > 0
        try
            data_up = extract_window(actual_rpm, broadcast_rpm.time(idx_up), cmd_high, 1);
            extracted_data{end+1} = data_up;
        catch, end
    end
    
    % Step Down
    idx_down = 0;
    for i = 2:height(broadcast_rpm)
        if broadcast_rpm.rpm(i-1) == cmd_high && broadcast_rpm.rpm(i) == cmd_low
            idx_down = i; break;
        end
    end
    if idx_down > 0
        try
            data_down = extract_window(actual_rpm, broadcast_rpm.time(idx_down), cmd_low, 1);
            extracted_data{end+1} = data_down;
        catch, end
    end
end

% 4. Window Extractor
function data = extract_window(actual_tbl, t_trigger, u_val, duration)
    idx_start = find(actual_tbl.time >= t_trigger, 1);
    t_end = actual_tbl.time(idx_start) + duration;
    idx_end = find(actual_tbl.time >= t_end, 1);
    if isempty(idx_end), idx_end = height(actual_tbl); end
    
    if (idx_end - idx_start) < 20, error('Short data'); end
    
    data.t = actual_tbl.time(idx_start:idx_end) - actual_tbl.time(idx_start);
    data.y_meas = double(actual_tbl.rpm(idx_start:idx_end));
    data.u_cmd = double(u_val);
end