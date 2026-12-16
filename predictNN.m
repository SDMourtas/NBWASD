function Y=predictNN(X,model,M,Z,r)
% function for predicting

YY=[X;zeros(Z,1)];
for i=1:Z
    if r==1
YY(M+i)=model.predictFcn(YY(i:M-1+i)');
    elseif r==2
YY(M+i)=predict(model,YY(i:M-1+i))';
    end
end
Y=YY(end-Z+1:end);