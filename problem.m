function [X_train,Y_train,X_test,Y_test,p,dmax]=problem(x)
% Input data and parameters
warning off
% Energy_FRED data type: Index, Monthly, Not seasonally adjusted
fetchFredData = @(seriesID) ...
    readtimetable(sprintf('https://fred.stlouisfed.org/graph/fredgraph.csv?id=%s', ...
    seriesID), 'MissingRule', 'fill');
Energy_FRED = { ...    
    'DCOILWTICO', 'DCOILBRENTEU', 'DPROPANEMBTX', ... % Petroleum & Refined Products    
    'PNGASJPUSDM', ... % Natural Gas & Coal    
    'APU000072610', ... % Electricity & Utilities    
    'CUSR0000SACE'}; % Aggregate Energy Indices
d = fetchFredData(Energy_FRED{x}); data=d{:,1};
if x<4
k1=find(d.observation_date=={'2025-10-01'});
k2=find(d.observation_date=={'2026-10-01'});
else
k1=find(d.observation_date=={'2018-01-01'});
k2=find(d.observation_date=={'2026-07-01'});
end
if isempty(k1) && ~isempty(k2)
    data=data(1:k2);
elseif isempty(k2) && ~isempty(k1)
    data=data(k1-1:end);
else
    data=data(k1:k2);
end

[row,col]=find(isnan(data));
while ~isempty(row)
data(row,col)=data(row-1,col);
[row,col]=find(isnan(data));
end

if x<4
Z=43;               % number of forecasting data 22 43 66
else
Z=24;               % number of forecasting data
end
G=length(data)-Z;   % total number of observations for training
s=0.75;             % percentage train-test

tr=round(s*G);
X_train=data(1:tr,1); Y_train=data(tr+1:G,1);  % train set
X_test=data(1:G,1); Y_test=data(G+1:G+Z,1);    % test set
rng(0); for k = 1:100; rand;end

p=0.8;   % cross validation percentage split
dmax=20; % maximum number of hidden-layer