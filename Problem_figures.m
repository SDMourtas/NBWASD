function Problem_figures(pred_test,X_test,Y_test,E,EE,EEE,Em,E2,EE2,Em2,Z)
E2(E2==inf)=1000;

figure
semilogy(1:length(E),E,'Color',[0.4940 0.1840 0.5560])
hold on
semilogy(1:length(E2),E2,'--','Color',[0.4660 0.6740 0.1880])
plot(find(E==Em),Em,'.','Color',[0.9290 0.6940 0.1250],...
    'MarkerSize',16)
plot(find(E2==Em2),Em2,'.','Color',[0.9290 0.6940 0.1250],...
    'MarkerSize',16)
xlabel('Time Delays');ylabel('MAPE %');xlim([1 length(E)])
legend('BWASD','WASD','Min Points')
hold off

figure
semilogy(1:length(EE),EE,'Color',[0.4940 0.1840 0.5560])
hold on
semilogy(1:length(EE2),EE2,'--','Color',[0.4660 0.6740 0.1880])
plot(find(EE==Em),Em,'.','Color',[0.9290 0.6940 0.1250],...
    'MarkerSize',16)
plot(find(EE2==Em2),Em2,'.','Color',[0.9290 0.6940 0.1250],...
    'MarkerSize',16)
xlabel('Hidden Layer Iterations');ylabel('MAPE %');xlim([1 length(EE)])
legend('BWASD','WASD','Min Points')
hold off

figure
semilogy(0:length(EEE)-1,EEE,'Color',[0.4940 0.1840 0.5560])
hold on
plot(find(EEE==Em)-1,Em,'.','Color',[0.9290 0.6940 0.1250],...
    'MarkerSize',16)
xlabel('BAS Iterations');ylabel('MAPE %');xlim([0 length(EEE)-1])
legend('BWASD','Min Point')
hold off

figure
R=length(X_test);
plot(1:R+Z,[X_test;Y_test],'Color',[0.8500 0.3250 0.0980])
hold on
plot(R:R+Z,[X_test(end);pred_test(:,1)],'--','Color',[0.3010 0.7450 0.9330])
plot(R:R+Z,[X_test(end);pred_test(:,2)],'-.','Color',[0.4940 0.1840 0.5560])
plot(R:R+Z,[X_test(end);pred_test(:,3)],'--','Color',[0.4660 0.6740 0.1880])
plot(R:R+Z,[X_test(end);pred_test(:,4)],'-.','Color',[0.6350 0.0780 0.1840])
plot(R:R+Z,[X_test(end);pred_test(:,5)],'--','Color',[0.9290 0.6940 0.1250])
plot(R:R+Z,[X_test(end);pred_test(:,6)],'-.','Color',[0.9 0.7 0.8])
plot(R:R+Z,[X_test(end);pred_test(:,7)],':','Color',[0 0 1])
plot(R:R+Z,[X_test(end);pred_test(:,8)],':','Color',[0 1 0])
plot(R:R+Z,[X_test(end);pred_test(:,9)],':','Color',[1 0.5 0])
plot(R:R+Z,[X_test(end);pred_test(:,10)],':','Color',[1 0 0.5])
legend('Actual','NBW','BWASD','WASD','LSVM','EGPR','EBT','LSTM','TRAN','NLV','ATSF')
xlabel('Time');ylabel('Price')
if R>150
xticks([1 67 174 240]); xticklabels({'10/2025','2/2026','6/2026','9/2026'}); xlim([1 R+Z])
else
xticks(1:2*12:R+Z); xticklabels({'2018','2020','2022','2024','2026'}); xlim([1 R+Z])
end
hold off


