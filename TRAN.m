function net = TRAN(X)
% A Transformer network for time series forecasting

XTrain = X(:, 1:end-1);
YTrain = X(:, end);

numFeatures = size(X, 2) - 1;
numResponses = 1;
numHiddenUnits = 64; % Hidden dimension (embedding size)
numHeads = 4;        % Multi-Head Attention

layers = [ ...
    sequenceInputLayer(numFeatures, 'Name', 'input')
    
    % Positional Encoding / Addition
    fullyConnectedLayer(numHiddenUnits, 'Name', 'fc_embed')
    
    % Transformer Encoder Block (Self-Attention & Feed-Forward)
    selfAttentionLayer(numHeads, numHiddenUnits, 'Name', 'self_attention')
    dropoutLayer(0.2, 'Name', 'dropout_attn')
    
    % Feed-Forward Fully Connected Layers
    fullyConnectedLayer(32, 'Name', 'fc_hidden')
    reluLayer('Name', 'relu')
    dropoutLayer(0.2, 'Name', 'dropout_fc')
    
    % Final layer
    fullyConnectedLayer(numResponses, 'Name', 'fc_out')
    regressionLayer('Name', 'regression')];

maxEpochs = 100;
miniBatchSize = 20;

options = trainingOptions('adam', ...
    'MaxEpochs', maxEpochs, ...
    'MiniBatchSize', miniBatchSize, ...
    'InitialLearnRate', 0.01, ...
    'GradientThreshold', 1, ...
    'Shuffle', 'never', ...
    'Verbose', 0);

net = trainNetwork(XTrain', YTrain', layers, options);