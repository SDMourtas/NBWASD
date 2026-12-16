function [W_M,Mbest,N_M,b_M,E_Mm,E_M,EE_M,EEE_M,V_M]=BWASD(X,Y,p,dmax)
% function for finding the optimal hidden-layer neurons weights of the
% neuronet
tmax=20;dt=5;delta=5;eta_delta=0.95;eta_d=0.95;
S=round(length(X)/3); E_M=zeros(S,1); E_Mm=inf;

for M=1:S
    % find the optimal hidden-layer neurons weights of the neuronet
    
    N=[];  % the neurons number of the hidden layer (i.e., hidneurons)
    Em=inf; E=zeros(dmax,1); V=E;  b=rand(1,M); % Initialization
    XY=test_NN(X,Y,M); X1=XY(:,1:end-1); Y1=XY(:,end);
    G=length(Y1);
    G1=round(p*G); % size of data fitting
    G2=G-G1;       % size of data validation

for d=0:dmax-1
    Em2=inf; E2=zeros(tmax+1,1); N2=N; b2=b; V2=E2;
    for t=0:tmax
        r=rands(1,M); r=r/(eps+norm(r));
        xr=b+dt*r; xl=b-dt*r;
        Er=fitness(X1,Y1,xr,M,[N2;d],G1,G2);
        El=fitness(X1,Y1,xl,M,[N2;d],G1,G2);
        x=b+delta*r*sign(Er-El);
        Ev=fitness(X1,Y1,x,M,[N2;d],G1,G2);
        E2(t+1)=Ev;
        if Ev<Em2
            Em2=E2(t+1);N2=[N;d];b2=x;
        end
        delta=eta_delta*delta;
        dt=eta_d*dt+0.001; V2(t+1)=dt;
    end
    E(d+1)=Em2;
    if E(d+1)<Em
        Em=E(d+1);N=N2;b=b2;EE=E2;V=V2;
    end
end

    % output
    Q=Qmatrix2(X1.*b,M,N);
    W=pinv(Q)*Y; 

    E_M(M)=Em;
    if E_M(M)<E_Mm
        W_M=W;E_Mm=E_M(M);N_M=N;b_M=b;EE_M=E;EEE_M=EE;V_M=V;Mbest=M;
    end

end