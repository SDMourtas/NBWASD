function E = error_pred(XX, Y)

E{1,1} = 'RMSE';
E{2,1} = 'MAE';
E{3,1} = 'MAPE (%)';
E{4,1} = 'MASE';
E{5,1} = 'TIC';
E{6,1} = 'MDA';
E{7,1} = 'DM p-value';

Y = Y(:);
Z = length(Y);
K = size(XX, 2);

e_bench = Y - XX(:, 1);
e_bench(isnan(e_bench) | isinf(e_bench)) = 1e6;

for i = 2:K+1
    X = XX(:, i-1);
    X = X(:);
    
    if length(X) ~= Z
        error('The dimensions of prediction X do not match Y.');
    end
    
    R = X - Y;
    R(isnan(R) | isinf(R)) = 1e6;
    
    % 1. RMSE (Root Mean Squared Error)
    E{1,i} = sqrt(sum(R.^2) / Z);
    
    % 2. MAE (Mean Absolute Error)
    E{2,i} = sum(abs(R)) / Z;
    
    % 3. MAPE (%) 
    R_mape = abs(R) ./ (abs(Y) + eps);
    R_mape(isnan(R_mape) | isinf(R_mape)) = 1;
    E{3,i} = (100 / Z) * sum(R_mape);
    
    % 4. MASE (Mean Absolute Scaled Error)
    den_mase = sum(abs(Y(2:end) - Y(1:end-1)));
    if den_mase == 0 || isnan(den_mase) || isinf(den_mase)
        E{4,i} = 1.0;
    else
        E{4,i} = (sum(abs(R)) / Z) / (den_mase / (Z - 1));
    end
    
    % 5. TIC (Theil's Inequality Coefficient)
    num_tic = sqrt(sum(R.^2) / Z);
    den_tic = sqrt(sum(X.^2) / Z) + sqrt(sum(Y.^2) / Z) + eps;
    E{5,i} = num_tic / den_tic;
    
% 6. MDA (Mean Directional Accuracy)
if Z > 1
    actual_dir = sign(Y(2:end) - Y(1:end-1));
    
    pred_dir = sign(X(2:end) - Y(1:end-1));
    
    actual_dir(actual_dir == 0) = 1;
    pred_dir(pred_dir == 0)     = 1;
    
    E{6,i} = sum(actual_dir == pred_dir) / (Z - 1);
else
    E{6,i} = 0;
end
    
    % 7. Diebold-Mariano Test (DM p-value) vs 1st model
    if i == 2
        E{7,i} = 1.0; 
    else
        e_model = R;
        % Squared Loss Differential
        d = (e_bench.^2) - (e_model.^2);
        
        mean_d = mean(d);
        var_d  = var(d);
        
        if var_d == 0 || isnan(var_d)
            E{7,i} = 1.0;
        else
            DM_stat = mean_d / sqrt(var_d / Z);
            % Two-tailed p-value
            p_val = 2 * (1 - normcdf(abs(DM_stat)));
            E{7,i} = p_val;
        end
    end
end