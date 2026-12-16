function Y=predictN(X,M,W,N,b,X_min,X_max,Z,VX,a,r)
% function for predicting
X_N=Normalization(X,X_min,X_max);

if nargin==11

YY=[X_N;zeros(Z,1)];
for i=1:Z
    if r==1
Q=Qmatrix2(YY(i:M-1+i)'.*b,M,N);
    elseif r==2
Q=Qmatrix(YY(i:M-1+i)',M,N,b);
    end
Y1=Q*W; Y2=YY(M-1+i); 
    if isnan(Y1) || isinf(Y1) || Y1 < -0.60 || Y1 > -0.15
        Y1 = Y2;
    end
YY(M+i)=OLAF(Y1,Y2,VX,a);
end

else

fis = readfis('NLC_TS');
diffs = abs(diff(X_N));
sigma_step = median(diffs) + 1e-4;
if isnan(sigma_step) || sigma_step < 1e-4
    sigma_step = std(X_N) * 0.1;
end
max_step = 3 * max(std(diffs), sigma_step);
YY = [X_N; zeros(Z, 1)];
for i = 1:Z
    window = YY(i : M-1+i);
    Q = Qmatrix2(window' .* b, M, N);
    Y1 = Q * W; 
    Y2 = window(end);
    if isnan(Y1) || isinf(Y1) || abs(Y1) > 2
        trend = mean(diff(window));
        if isnan(trend), trend = 0; end
        Y1 = Y2 + trend;
    end    
    YY(M+i) = neutrosophic_filter(Y1, Y2, sigma_step, max_step, fis);
end

end

Y_N = YY(end-Z+1:end);
Y=(Y_N+0.5)*(4*X_max-4*X_min)+X_min;