%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%  A 3-layer feed-forward neuronet model for time-series modeling   %
%  and forecasting problems, trained by a NBWASD algorithm.         %
%  (version 1.0)                                                    %
%                                                                   %
%  Developed in MATLAB R2025a                                       %
%                                                                   %
%  Author and programmer: S.D. Mourtas, V.N. Katsikis               %
%                                                                   %
%   e-Mail: spirmour@econ.uoa.gr                                    %
%           vaskatsikis@econ.uoa.gr                                 %
%                                                                   %
%   Main paper: H.Jerbi, H.Alharbi, L.Ladhar, T.E.Simos, S.B.Aoun,  %
%   S.D.Mourtas, V.N.Katsikis, "Enhancing Energy Market Time Series %
%   Prediction via a Neutrosophic-Controlled and Bio-Inspired WASD  %
%   Neural Network", (submitted)                                    %
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clear 
close all
clc

% Choose forecasting problem (for x = 1:6)
x=1; 
[X_train,Y_train,X_test,Y_test,p,dmax]=problem(x);
Z=length(Y_test); % number of forecasting prices

%% Training
% Data Preprocessing: Normalization
[XY_N,X_min,X_max]=Normalization([X_train;Y_train]); 
X_N=XY_N(1:length(X_train));
Y_N=XY_N(length(X_train)+1:end);

% Neuronet models Training
tic;[W,M,N,b,Em,E,EE,EEE,V2]=BWASD(X_N,Y_N,p,dmax);toc % BWASD model
tic;[W1,M1,N1,c,Em1,E1,EE1]=MWASDT(X_N,Y_N,p,dmax);toc % WASD model

X=test_NN(X_train,Y_train,M);
tic;TM_LSVM = LSVM(X);toc  % Linear SVM model
tic;TM_EGPR = EGPR(X);toc  % Exponential GRP model
tic;TM_EBT = EBT(X);toc    % Ensemble Bagged Trees model
tic;TM_LSTM = LSTM(X);toc  % Long Short-Term Memory model
tic;TM_TRAN = TRAN(X);toc  % Transformer model
tic;TM_NLV = NLV(X);toc    % NaiveLastValue model
tic;TM_ATSF = ATSF(X,1,1,1,1);toc   % NaiveLastValue model


%% Predict
X_tr=X_train(end-M+1:end); VX=var(X_tr); X_te=X_test(end-M+1:end); ZZ=length(Y_train);
X_tr1=X_train(end-M1+1:end); VX1=var(X_tr1); X_te1=X_test(end-M1+1:end); a=0.5; 

pred1_tr=predictN(X_tr,M,W,N,b,X_min,X_max,ZZ);
pred2_tr=predictN(X_tr,M,W,N,b,X_min,X_max,ZZ,VX,a,1);
pred3_tr=predictN(X_tr1,M1,W1,N1,c,X_min,X_max,ZZ,VX1,a,2);
pred4_tr=predictNN(X_tr,TM_LSVM,M,ZZ,1);
pred5_tr=predictNN(X_tr,TM_EGPR,M,ZZ,1);
pred6_tr=predictNN(X_tr,TM_EBT,M,ZZ,1);
pred7_tr=predictNN(X_tr,TM_LSTM,M,ZZ,2);
pred8_tr=predictNN(X_tr,TM_TRAN,M,ZZ,2);
pred9_tr=TM_NLV.predictFcn(X_tr,ZZ);
pred10_tr=predictNN(X_tr,TM_ATSF,M,ZZ,1);

pred1=predictN(X_te,M,W,N,b,X_min,X_max,Z);
pred2=predictN(X_te,M,W,N,b,X_min,X_max,Z,VX,a,1);
pred3=predictN(X_te1,M1,W1,N1,c,X_min,X_max,Z,VX1,a,2);
pred4=predictNN(X_te,TM_LSVM,M,Z,1);
pred5=predictNN(X_te,TM_EGPR,M,Z,1);
pred6=predictNN(X_te,TM_EBT,M,Z,1);
pred7=predictNN(X_te,TM_LSTM,M,Z,2);
pred8=predictNN(X_te,TM_TRAN,M,Z,2);
pred9=TM_NLV.predictFcn(X_te,Z);
pred10=predictNN(X_te,TM_ATSF,M,Z,1);

% Error of train data
pred_tr=[pred1_tr,pred2_tr,pred3_tr,pred4_tr,pred5_tr,pred6_tr,pred7_tr,pred8_tr,pred9_tr,pred10_tr];
EPTe_tr=error_pred(pred_tr,Y_train); 

% Error of test data
pred_test=[pred1,pred2,pred3,pred4,pred5,pred6,pred7,pred8,pred9,pred10];
EPTe_te=error_pred(pred_test,Y_test); 

%% Figures
Problem_figures(pred_test,X_test,Y_test,E,EE,EEE,Em,E1,EE1,Em1,Z)
rng("default")
