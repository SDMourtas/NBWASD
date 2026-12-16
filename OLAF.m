function Y=OLAF(Y1,Y2,VX,a)
% Output Layer Activation Function
r=abs(abs(Y1)-abs(Y2))>VX*a;
Y(r)=Y2(r)+((Y1(r)>Y2(r))-(Y1(r)<Y2(r)))*VX*a;
Y(~r)=Y1(~r); 
Y=Y';
