function Y = neutrosophic_filter(Y1, Y2, sigma_step, max_step, fis)

delta = Y1 - Y2;
jump = abs(delta);

input_val = min(max(jump / (3 * sigma_step), 0), 1);

neutro_out = evalfis(fis, input_val);
T = neutro_out(1); % Truth
I = neutro_out(2); % Indeterminacy
F = neutro_out(3); % Falsity

denom = T + 0.5 * I + F;
if denom > 0
    gamma = T / denom;
else
    gamma = 0.5;
end

delta_controlled = sign(delta) * min(jump * gamma, max_step);

Y = Y2 + delta_controlled;

if Y < -0.55
    Y = -0.55;
elseif Y > -0.20
    Y = -0.20;
end

if isnan(Y) || isinf(Y)
    Y = Y2;
end