function model = NLV(X)
% Naive Last-Value Baseline Model

YTrain = X(:, end);

model.LastValue = YTrain(end);
model.predictFcn = @(XTest,Z) repmat(model.LastValue, Z, 1);