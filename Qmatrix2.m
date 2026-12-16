function Q=Qmatrix2(X,M,D)
% function for calculating the matrix Q

d=length(D); Q=zeros(size(X,1),M*d); 
for i=1:d
    r=X.^D(i);
    Q(:,M*(i-1)+1:M*i)=r; % Type: power  
end