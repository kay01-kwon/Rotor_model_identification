%% 1. [입력] 검증할 파라미터 설정 (User Input)
clear; clc; close all;

% -----------------------------------------------------------
% 최적화로 얻은 파라미터 값을 여기에 직접 입력하세요.
% p1 = 12.1736156138338;   % Friction
% p2 = 0.00115207639605569;   % Drag
% p3 = 137.295497674324; % Gain (Stiffness)

p1 = 22.0219;
p2 = 0.0042;
p3 = 463.0571;

% 하드웨어 가속도 한계 (설정한 값)
MAX_ACCEL_EPOS = 15000; 

% 분석할 데이터 폴더 목록
folder_list = {'low_small','low_mid', 'low_large',...
    'mid_small','mid_mid','mid_large',...
    'high_small', 'high_mid','high_large'};
% -----------------------------------------------------------

% 파라미터 벡터로 묶기
final_params = [p1 p2 p3];


%% 2. 데이터 로드 (Data Loading)
data_list = {};
fprintf('데이터 로드 중...\n');

for i = 1:length(folder_list)
    folder_name = folder_list{i};
    try
        % Up/Down 데이터 추출 (이전과 동일한 로직)
        extracted = load_process_data_both(folder_name);
        for k = 1:length(extracted)
            data_list{end+1} = extracted{k};
        end
        fprintf('  - Loaded: %s\n', folder_name);
    catch ME
        fprintf('  [!] %s 로드 실패: %s\n', folder_name, ME.message);
    end
end

if isempty(data_list), error('데이터가 없습니다.'); end


%% 3. 검증 시뮬레이션 및 그래프 그리기 (Verification & Plotting)

% --- Figure 1: 시간 영역 비교 (Time Domain) ---
num_plots = length(data_list);
cols = 4; rows = ceil(num_plots / cols);

figure('Name', '검증 결과: 시간 응답 비교', 'Color', 'w', 'Position', [50 50 1400 800]);

all_residuals = []; % 잔차 모음

for i = 1:num_plots
    subplot(rows, cols, i);
    data = data_list{i};
    
    % [핵심] 최적화 없이, 입력된 파라미터로 시뮬레이션만 수행
    y0 = [data.y_meas(1); 0; zeros(6,1)];
    [~, Y_sim] = ode45(@(t,y) augmented_ode(t, y, final_params, data.u_cmd, MAX_ACCEL_EPOS), ...
                       data.t, y0);
    w_model = Y_sim(:,1);
    
    % 잔차 저장
    r = data.y_meas - w_model;
    all_residuals = [all_residuals; r];
    
    % 플롯
    plot(data.t, data.y_meas, 'k.', 'MarkerSize', 4); hold on;
    plot(data.t, w_model, 'r-', 'LineWidth', 1.5);
    yline(data.u_cmd, 'b:', 'LineWidth', 1);
    
    % 스타일
    if data.u_cmd > data.y_meas(1), type='UP'; else, type='DN'; end
    title(sprintf('[%d] %s: %.0f', i, type, data.u_cmd), 'FontSize', 10);
    grid on; axis tight;
    if i==1, legend('Actual','Model','Target','Location','best'); end
end


% --- Figure 2: 잔차 히스토그램 (Residual Histogram) ---
mu = mean(all_residuals);
sigma = std(all_residuals);

figure('Name', '검증 결과: 잔차 분석', 'Color', 'w', 'Position', [200 200 700 500]);

% 히스토그램
h = histogram(all_residuals, 80, 'Normalization', 'pdf');
h.FaceColor = [0.2 0.6 0.8]; h.EdgeColor = 'w'; hold on;

% 정규분포 곡선
x_range = linspace(min(all_residuals), max(all_residuals), 200);
plot(x_range, normpdf(x_range, mu, sigma), 'r-', 'LineWidth', 2.5);
xline(mu, 'k--', 'LineWidth', 1.5);

% 결과 텍스트
title(sprintf('Residual Analysis (Mean: %.2f, Std: %.2f RPM)', mu, sigma), 'FontSize', 14);
xlabel('Error (RPM)'); ylabel('Density'); grid on;
legend('Residuals', 'Gaussian Fit', 'Mean Bias');

fprintf('\n=== 검증 완료 ===\n');
fprintf('적용된 파라미터: p1=%.4f, p2=%.4f, p3=%.4f\n', p1, p2, p3);
fprintf('평균 오차(Bias): %.4f RPM\n', mu);
fprintf('표준 편차(Std):  %.4f RPM\n', sigma);


%% ---------------- Local Functions ----------------
% (시뮬레이션에 필요한 함수들만 포함)

function dY = augmented_ode(t, Y, params, u_cmd, max_accel)
    w = Y(1); w_dot = Y(2);
    S = reshape(Y(3:end), 2, 3);
    p1 = params(1); p2 = params(2); p3 = params(3);
        
    % 물리적 가속도
    jerk_phys = -(p1 + p2*w)*w_dot + p3*(u_cmd - w);
    jerk_phys = min(max(jerk_phys, -250000), 250000);
    
    % Saturation 체크
    is_sat = false;
    if (w_dot >= max_accel && jerk_phys > 0)
        wd_eff = max_accel;
        jk_eff = 0; 
        is_sat = true;
    elseif (w_dot <= -max_accel && jerk_phys < 0)
        wd_eff = -max_accel; 
        jk_eff = 0; 
        is_sat = true;
    else
        wd_eff = w_dot; 
        jk_eff = jerk_phys;
    end
    
    % Jacobian (Sensitivity 적분을 위해 필요하지만, 플롯만 할 땐 사실 S는 안 써도 됨.
    % 하지만 ode45 에러 방지를 위해 구조 유지)
    if is_sat
        Jx = [0, 1; 0, 0]; Jtheta = zeros(2,3);
    else
        Jx = [0, 1; (-p2*w_dot - p3), -(p1 + p2*w)];
        Jtheta = [0, 0, 0; -w_dot, -w*w_dot, (u_cmd - w)];
    end
    
    dS = Jx*S + Jtheta;
    dY = [wd_eff; jk_eff; dS(:)];
end

function extracted = load_process_data_both(folder_name)
    % (이전과 동일한 데이터 로드 함수 - 생략 가능하지만 실행을 위해 포함)
    % 실제 사용 시에는 이전에 작성된 함수 내용을 그대로 쓰시거나 파일에 저장해두세요.
    % 여기서는 핵심 로직만 간략히 적습니다.
    
    extracted = {};
    fname_act = fullfile(folder_name, 'uav_actual_rpm.csv');
    fname_cmd = fullfile(folder_name, 'uav_broadcast.csv');
    
    if ~isfile(fname_act), return; end
    
    tbl_act = readtable(fname_act);
    tbl_cmd = readtable(fname_cmd);
    
    t0 = tbl_act.bag_timestamp(1);
    tbl_act.time = double(tbl_act.bag_timestamp - t0)*1e-9;
    tbl_cmd.time = double(tbl_cmd.bag_timestamp - t0)*1e-9;
    
    cmd_high = max(tbl_cmd.rpm);
    cmd_low = min(tbl_cmd.rpm);
    
    % Up
    idx_up = find(diff(tbl_cmd.rpm) > 100, 1);
    if ~isempty(idx_up)
        d = extract_window(tbl_act, tbl_cmd.time(idx_up+1), cmd_high);
        extracted{end+1} = d;
    end
    % Down
    idx_down = find(diff(tbl_cmd.rpm) < -100, 1);
    if ~isempty(idx_down)
        d = extract_window(tbl_act, tbl_cmd.time(idx_down+1), cmd_low);
        extracted{end+1} = d;
    end
end

function data = extract_window(tbl, t_trig, u_val)
    idx_s = find(tbl.time >= t_trig, 1);
    t_e = tbl.time(idx_s) + 1.0;
    idx_e = find(tbl.time >= t_e, 1);
    if isempty(idx_e), idx_e = height(tbl); end
    data.t = tbl.time(idx_s:idx_e) - tbl.time(idx_s);
    data.y_meas = double(tbl.rpm(idx_s:idx_e));
    data.u_cmd = double(u_val);
end