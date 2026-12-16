function trainedModel = ATSF(X, p, d, q, Z)
% ARIMA Time Series Forecasting Model

YTrain = X(:, end);

Mdl = arima('Constant', 0, 'ARLags', 1:p, 'D', d, 'MALags', 1:q);
EstMdl = estimate(Mdl, YTrain, 'Display', 'off');

trainedModel.EstModel = EstMdl;
trainedModel.predictFcn = @(XTest) forecast(EstMdl, Z, 'Y0', YTrain);