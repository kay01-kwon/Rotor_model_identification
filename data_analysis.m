%% Load and Plot RPM Data from Two Topics
clear; clc; close all;

% Load CSV files

folder_name = 'mid_mid';


file_name_actual_rpm = strcat(folder_name,'/','uav_actual_rpm.csv');
file_name_broadcast = strcat(folder_name,'/', 'uav_broadcast.csv');

actual_rpm = readtable(file_name_actual_rpm);
broadcast_rpm = readtable(file_name_broadcast);

% Convert timestamps to relative time (seconds from start)
actual_rpm.time = (actual_rpm.bag_timestamp - actual_rpm.bag_timestamp(1)) * 1e-9;
broadcast_rpm.time = (broadcast_rpm.bag_timestamp - actual_rpm.bag_timestamp(1)) * 1e-9;

max_cmd_rpm = max(broadcast_rpm.rpm);
min_cmd_rpm = min(broadcast_rpm.rpm);

N = length(broadcast_rpm.rpm);

idx_step_up = 0;
idx_step_down = 0;

for i = 2:N
    
    if broadcast_rpm.rpm(i-1) == min_cmd_rpm && broadcast_rpm.rpm(i) == max_cmd_rpm
        idx_step_up = i;
    elseif broadcast_rpm.rpm(i-1) == max_cmd_rpm && broadcast_rpm.rpm(i) == min_cmd_rpm
        idx_step_down = i;
    end

end

idx_step_up_start = idx_step_up;
idx_step_up_end = idx_step_up + 100;

time_step_up_start = broadcast_rpm.time(idx_step_up_start);
time_step_up_end = broadcast_rpm.time(idx_step_up_end);

tol = 5*1e-3;

idx_step_up_start_rpm = find(abs(actual_rpm.time - time_step_up_start) < tol)
idx_step_up_end_rpm = find(abs(actual_rpm.time - time_step_up_end) < tol)

idx_step_up_rpm_temp = find(actual_rpm.time - broadcast_rpm.time(idx_step_up) > tol);
idx_step_up_rpm = idx_step_up_rpm_temp(1);

time_step_up_init = actual_rpm.time(idx_step_up_rpm);
time_step_up_data = actual_rpm.time(idx_step_up_rpm:idx_step_up_end_rpm) - time_step_up_init;
rpm_step_up_data = actual_rpm.rpm(idx_step_up_rpm:idx_step_up_end_rpm);


model_func = @(tau, t) min_cmd_rpm*exp(-t/tau) + max_cmd_rpm*(1-exp(-t/tau));

tau_init = 1.0;

tau_opt = lsqcurvefit(model_func, tau_init, time_step_up_data, rpm_step_up_data);

fprintf('Optimal tau: %.4f\n',tau_opt)

rpm_model_step_up = model_func(tau_opt, time_step_up_data);


figure(1)

plot(time_step_up_data, rpm_step_up_data)
hold on;

plot(time_step_up_data, rpm_model_step_up)

legend('data', 'model')
grid on