function Ev=fitness(X,Y,b,M,N,G1,G2)
% fitness function

% WDD Method
Q=Qmatrix2(X.*b,M,N);
W=pinv(Q(1:G1,:))*Y(1:G1); 
Ev=100/G2*sum(abs((Q(G1+1:end,:)*W-Y(G1+1:end))./Y(G1+1:end))); % MAPE