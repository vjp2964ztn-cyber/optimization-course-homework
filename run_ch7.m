function run_ch7()
%% ================================================================
%% 第7章  无约束优化的二阶方法仿真
%%   实验1  逻辑回归参数估计：梯度法 / 修正Cholesky牛顿法 / 修正特征值牛顿法
%%                            / SR1 / DFP / BFGS
%%   实验2  二次正交距离回归（ODR）：最小二乘与ODR的对比
%% 运行方法：在 MATLAB 命令行输入  run_ch7
%% ================================================================
clc; close all;
here = fileparts(mfilename('fullpath'));
figdir = fullfile(here,'fig');
if ~exist(figdir,'dir'), mkdir(figdir); end
set(0,'DefaultAxesFontName','SimHei','DefaultTextFontName','SimHei', ...
      'DefaultAxesFontSize',10);
rng(7);

%% ================= 实验1：逻辑回归 =================
d = 4;  N = 300;                       % 4个特征，300个样本
X = randn(d,N);  X = (X-mean(X,2))./std(X,0,2);   % 标准化
wtrue = [1.2;-2.0;1.5;0.6];  b0 = -0.4;
p  = sigm(wtrue'*X + b0);
y  = double(rand(1,N) < p);            % 按伯努利分布生成类别标签
y  = y(:);                             % 统一为 N×1 列向量（与 X1'*theta 同向）
X1 = [ones(1,N); X];                   % 第一行补 1，对应常数项
fprintf('================ 实验1：逻辑回归  f(theta)=sum log(1+e^{x_i''theta})-y_i x_i''theta ================\n');
fprintf('样本数 N=%d，特征维数 d=%d，正类比例 %.3f\n\n',N,d,mean(y));

th0 = zeros(d+1,1);
tol = 1e-8;        % 停止准则 ||grad f||^2 <= tol（与教材一致）

% (1) 固定步长梯度法：s = 1/L，L 为 Hessian 的上界 0.25*lambda_max(X1'X1)
Lc = 0.25*max(eig(X1'*X1));
[t1,F1,G1,K1,T1] = gd_logi(X1,y,th0,1/Lc,tol,50000);

% (2) 精确线搜索梯度法
[t2,F2,G2,K2,T2] = gd_logi_exact(X1,y,th0,tol,50000);

% (3) 修正 Cholesky 牛顿法
[t3,F3,G3,K3,T3] = newton_modchol(X1,y,th0,tol,500);

% (4) 修正特征值牛顿法
[t4,F4,G4,K4,T4] = newton_modeig(X1,y,th0,tol,500);

% (5)(6)(7) 拟牛顿法
[t5,F5,G5,K5,T5] = qnewton(X1,y,th0,'sr1',tol,2000);
[t6,F6,G6,K6,T6] = qnewton(X1,y,th0,'dfp',tol,2000);
[t7,F7,G7,K7,T7] = qnewton(X1,y,th0,'bfgs',tol,2000);

names = {'固定步长梯度法','精确线搜索梯度法','修正Cholesky牛顿法', ...
         '修正特征值牛顿法','SR1','DFP','BFGS'};
TH = {t1,t2,t3,t4,t5,t6,t7};
FF = {F1,F2,F3,F4,F5,F6,F7};
GG = {G1,G2,G3,G4,G5,G6,G7};
KK = [K1 K2 K3 K4 K5 K6 K7];
TT = [T1 T2 T3 T4 T5 T6 T7];

fprintf('%-22s %8s %14s %14s %10s\n','算法','迭代次数','||grad f||^2','损失函数值','CPU时间(s)');
fprintf('%s\n',repmat('-',1,74));
for i = 1:numel(names)
    fprintf('%-22s %8d %14.3e %14.8f %10.4f\n',names{i},KK(i),GG{i}(end),FF{i}(end),TT(i));
end
thref = TH{7};
fprintf('\n各算法所得参数与 BFGS 解的最大偏差：\n');
for i = 1:numel(names)
    fprintf('  %-22s %.3e\n',names{i},max(abs(TH{i}-thref)));
end
fprintf('\n真实参数 theta*=[%.2f %.2f %.2f %.2f %.2f]''\n',b0,wtrue');
fprintf('BFGS 估计     =[%.3f %.3f %.3f %.3f %.3f]''\n',thref);

% ---------------- 图7-1：目标函数值下降 ----------------
C   = fig_pal();
mk  = {'o','s','^','d','v','>','p'};
lst = {'-','-','-','--','--','-.','-'};
h1  = fig_style('ch7-实验1a',1000,620);  hold on;
fref7 = min(cellfun(@(v) v(end), FF));        % 各算法最终值的下确界，作为 f*
for i = 1:numel(names)
    kv = 0:KK(i);  kv(kv==0) = 0.5;   % 对数轴不能含 0
    semilogx(kv,max(FF{i}-fref7,1e-16),'Color',C(i,:),'LineStyle',lst{i}, ...
             'Marker',mk{i},'MarkerSize',3,'MarkerFaceColor',C(i,:),'LineWidth',1.5);
end
set(gca,'XScale','log','YScale','log');
xlabel('迭代次数 k（对数刻度）');  ylabel('f(\theta_k)-f^*');
title('图7-1  逻辑回归中各算法的目标函数值下降过程（纵轴为与最优值之差）');
lgd1 = legend(names,'Orientation','horizontal','NumColumns',4,'Box','off');
try
    lgd1.Layout.Tile = 'south';
catch
    set(lgd1,'Location','southoutside');
end
fig_save(h1,fullfile(figdir,'ch7_1_logistic_loss.png'));

% ---------------- 图7-2：梯度范数平方下降 ----------------
h2 = fig_style('ch7-实验1b',1000,620);  hold on;
for i = 1:numel(names)
    kv = 0:KK(i);  kv(kv==0) = 0.5;   % 对数轴不能含 0
    semilogx(kv,max(GG{i},1e-18),'Color',C(i,:),'LineStyle',lst{i}, ...
             'Marker',mk{i},'MarkerSize',3,'MarkerFaceColor',C(i,:),'LineWidth',1.5);
end
set(gca,'XScale','log','YScale','log');
xlabel('迭代次数 k（对数刻度）');  ylabel('||\nabla f(\theta_k)||^2');
title('图7-2  逻辑回归中梯度范数平方的下降过程');
lgd2 = legend(names,'Orientation','horizontal','NumColumns',4,'Box','off');
try
    lgd2.Layout.Tile = 'south';
catch
    set(lgd2,'Location','southoutside');
end
fig_save(h2,fullfile(figdir,'ch7_2_logistic_grad.png'));

% ---------------- 图7-3：迭代次数对比（横向棒棒糖图） ----------------
h3 = fig_style('ch7-实验1c',860,520);
ax = axes(h3);  hold(ax,'on');
short = strrep(names,'修正Cholesky牛顿法','修正 Chol. 牛顿');
short = strrep(short,'修正特征值牛顿法','修正特征值牛顿');
short = strrep(short,'固定步长梯度法','固定步长梯度');
short = strrep(short,'精确线搜索梯度法','精确线搜索梯度');
[~,ord] = sort(KK,'ascend');
for ii = 1:numel(ord)
    i = ord(ii);
    plot(ax,[1 KK(i)],[ii ii],'-','Color',[0.82 0.82 0.82],'LineWidth',1.6, ...
         'HandleVisibility','off');
    plot(ax,KK(i),ii,'o','MarkerSize',9,'MarkerFaceColor',C(i,:), ...
         'MarkerEdgeColor','w','LineWidth',1.2);
    text(ax,KK(i)*1.15,ii,sprintf('%d',KK(i)),'FontSize',10, ...
         'VerticalAlignment','middle','Color',[0.25 0.25 0.25]);
end
set(ax,'XScale','log','YTick',1:numel(ord),'YTickLabel',short(ord), ...
       'YLim',[0.4 numel(ord)+0.6]);
xlim(ax,[0.8 max(KK)*2.0]);
xlabel('达到 ||\nabla f||^2 \leq 10^{-8} 所需迭代次数（对数刻度）');
title('图7-3  各算法的迭代次数对比（横轴对数）');
grid(ax,'on');  box(ax,'off');
fig_save(h3,fullfile(figdir,'ch7_3_logistic_iter.png'));

%% ================= 实验2：二次正交距离回归 =================
fprintf('\n================ 实验2：二次正交距离回归（ODR） ================\n');
M = 30;
xtrue = linspace(-2,2,M);
btrue = [1.0; 2.0; -0.9];
ytrue = btrue(1) + btrue(2)*xtrue + btrue(3)*xtrue.^2;
x = xtrue + 0.25*randn(1,M);                  % 自变量含测量误差
y = ytrue + 0.20*randn(1,M);                  % 因变量含测量误差

bLS = quadLS(x,y);                            % 普通最小二乘
fprintf('最小二乘估计 b_LS = [%.4f %.4f %.4f]''，残差平方和 %.4f\n', ...
        bLS(1),bLS(2),bLS(3),0.5*sum((bLS(1)+bLS(2)*x+bLS(3)*x.^2-y).^2));

[bODR,dODR,Jodr,Kodr,Jhist] = quadODR_BFGS(x,y,bLS);
fprintf('正交距离回归 b_ODR= [%.4f %.4f %.4f]''，目标函数值 %.4f，迭代 %d 次\n', ...
        bODR(1),bODR(2),bODR(3),Jodr,Kodr);
fprintf('真实参数    b*   = [%.4f %.4f %.4f]''\n',btrue(1),btrue(2),btrue(3));
fprintf('参数误差：最小二乘 %.4f，ODR %.4f\n', ...
        norm(bLS-btrue),norm(bODR-btrue));

% ---------------- 图7-4：两种拟合曲线（含正交残差） ----------------
h4 = fig_style('ch7-实验2a',940,620);
ax = axes(h4);  hold(ax,'on');
xx = linspace(min(x)-0.3,max(x)+0.3,500);
yc = bODR(1)+bODR(2)*xx+bODR(3)*xx.^2;

% 正交残差（观测点到 ODR 曲线的最近点连线）
for i = 1:M
    d2 = (xx-x(i)).^2 + (yc-y(i)).^2;
    [~,j] = min(d2);
    plot(ax,[x(i) xx(j)],[y(i) yc(j)],'-','Color',[0.45 0.72 0.45], ...
         'LineWidth',1.0,'HandleVisibility','off');
    plot(ax,xx(j),yc(j),'+','Color',[0.18 0.52 0.18],'MarkerSize',6, ...
         'HandleVisibility','off');
end

scatter(ax,x,y,46,'MarkerFaceColor',[0.55 0.55 0.55],'MarkerEdgeColor','w', ...
        'LineWidth',0.8,'DisplayName','观测数据');
plot(ax,xx,btrue(1)+btrue(2)*xx+btrue(3)*xx.^2,'--','Color',[0.30 0.30 0.30], ...
     'LineWidth',1.6,'DisplayName','真实曲线');
plot(ax,xx,bLS(1)+bLS(2)*xx+bLS(3)*xx.^2,'-','Color',C(1,:), ...
     'LineWidth',2.0,'DisplayName','最小二乘拟合');
plot(ax,xx,yc,'-','Color',C(4,:),'LineWidth',2.2,'DisplayName','ODR 拟合');

xlabel('x');  ylabel('y');
title('图7-4  最小二乘与正交距离回归的对比（绿线为 ODR 的正交残差）');
legend(ax,'Location','northeast','Box','off');
grid(ax,'on');  box(ax,'off');
fig_save(h4,fullfile(figdir,'ch7_4_odr_fit.png'));

% ---------------- 图7-5：ODR 目标函数的收敛过程 ----------------
h5 = fig_style('ch7-实验2b',860,540);  hold on;
kv = 0:Kodr;  kv(kv==0) = 0.5;   % 对数轴不能含 0
semilogx(kv,max(Jhist,1e-16),'-o','Color',C(4,:),'MarkerSize',4, ...
         'MarkerFaceColor',C(4,:),'LineWidth',1.8);
set(gca,'XScale','log','YScale','log');
xlabel('迭代次数 k（对数刻度）');  ylabel('J(\theta_k)');
title(sprintf('图7-5  ODR 目标函数的收敛过程（BFGS，共 %d 次迭代）',Kodr));
grid on;  box off;
fig_save(h5,fullfile(figdir,'ch7_5_odr_conv.png'));

fprintf('\n第7章仿真结束，图片已保存到：%s\n',figdir);
end

%% ==================== 逻辑回归相关函数 ====================

function v = sigm(u)
%% Sigmoid 函数（向量化，避免溢出）
v = 1./(1+exp(-u));
end

function L = logi_loss(theta,X1,y)
%% 逻辑回归损失函数（数值稳定形式）
u  = X1'*theta;                        % N×1
yy = y(:);                             % 统一成列向量，避免广播成矩阵
L = sum(max(u,0) + log1p(exp(-abs(u))) - yy.*u);
end

function g = logi_grad(theta,X1,y)
g = X1*(sigm(X1'*theta)-y(:));
end

function Hs = logi_hess(theta,X1,y)
s = sigm(X1'*theta);
Hs = X1*diag(s.*(1-s))*X1';
Hs = (Hs+Hs')/2;
end

function a = logi_ls(theta,dd,X1,y)
%% 二分法精确线搜索
dphi = @(a) dd'*X1*(sigm(X1'*(theta+a*dd))-y(:));
a = ls_bisect(dphi,1);
end

function [theta,F,Gn,K,tm] = gd_logi(X1,y,theta,s,tol,kmax)
%% 固定步长梯度法
F = logi_loss(theta,X1,y);  g = logi_grad(theta,X1,y);  Gn = g'*g;  K = 0;
tic;
while Gn(end) > tol && K < kmax
    theta = theta - s*g;
    F(end+1) = logi_loss(theta,X1,y);
    g = logi_grad(theta,X1,y);  Gn(end+1) = g'*g;  K = K+1;
end
tm = toc;
end

function [theta,F,Gn,K,tm] = gd_logi_exact(X1,y,theta,tol,kmax)
%% 精确线搜索梯度法
F = logi_loss(theta,X1,y);  g = logi_grad(theta,X1,y);  Gn = g'*g;  K = 0;
tic;
while Gn(end) > tol && K < kmax
    dd = -g;
    a  = logi_ls(theta,dd,X1,y);
    theta = theta + a*dd;
    F(end+1) = logi_loss(theta,X1,y);
    g = logi_grad(theta,X1,y);  Gn(end+1) = g'*g;  K = K+1;
end
tm = toc;
end

function [theta,F,Gn,K,tm] = newton_modchol(X1,y,theta,tol,kmax)
%% 修正 Cholesky 牛顿法
beta = 1e4;  delta = 1e-7;
F = logi_loss(theta,X1,y);  g = logi_grad(theta,X1,y);  Gn = g'*g;  K = 0;
tic;
while Gn(end) > tol && K < kmax
    Hs = logi_hess(theta,X1,y);
    [L,D,modify] = modifiedCholesky(Hs,beta,delta);
    if modify == 0
        vN = -L'\(D\(L\g));            % 纯牛顿步
        theta = theta + vN;
    else
        dd = -L'\(D\(L\g));            % 牛顿步的近似
        a  = logi_ls(theta,dd,X1,y);   % 用线搜索保证全局收敛
        theta = theta + a*dd;
    end
    F(end+1) = logi_loss(theta,X1,y);
    g = logi_grad(theta,X1,y);  Gn(end+1) = g'*g;  K = K+1;
end
tm = toc;
end

function [theta,F,Gn,K,tm] = newton_modeig(X1,y,theta,tol,kmax)
%% 修正特征值（谱分解）牛顿法
beta = 1e-6;  n1 = size(X1,1);
F = logi_loss(theta,X1,y);  g = logi_grad(theta,X1,y);  Gn = g'*g;  K = 0;
tic;
while Gn(end) > tol && K < kmax
    Hs = logi_hess(theta,X1,y);
    [U,D] = eig(Hs);  lam = diag(D);
    l1 = max(lam);  ln = min(lam);
    if ln > beta*(l1-ln)
        vN = -U*(lam.\(U'*g));
        theta = theta + vN;
    else
        c = abs(ln) + beta*(l1-ln);
        dd = -U*((lam+c)\(U'*g));
        a  = logi_ls(theta,dd,X1,y);
        theta = theta + a*dd;
    end
    F(end+1) = logi_loss(theta,X1,y);
    g = logi_grad(theta,X1,y);  Gn(end+1) = g'*g;  K = K+1;
end
tm = toc;
end

function [theta,F,Gn,K,tm] = qnewton(X1,y,theta,type,tol,kmax)
%% 拟牛顿法（SR1 / DFP / BFGS），W 近似 Hessian 的逆
r = 1e-8;  n1 = size(X1,1);
F = logi_loss(theta,X1,y);  g = logi_grad(theta,X1,y);  Gn = g'*g;  K = 0;
% 初始矩阵 W0 = (eta's)/(eta'eta) * I
th1 = theta + 0.01*g;  s = th1-theta;
g1  = logi_grad(th1,X1,y);  eta = g1-g;
W = ((eta'*s)/(eta'*eta))*eye(n1);
tic;
while Gn(end) > tol && K < kmax
    dd = -W*g;
    if g'*dd >= 0, dd = -g; W = eye(n1); end     % 保证下降方向
    a  = logi_ls(theta,dd,X1,y);
    th1 = theta + a*dd;
    g1  = logi_grad(th1,X1,y);
    s = th1-theta;  eta = g1-g;
    switch type
        case 'sr1'
            e1 = s - W*eta;  a1 = e1'*eta;
            if abs(a1) > r*sqrt((e1'*e1)*(eta'*eta))
                W = W + (e1*e1')/a1;
            end
        case 'dfp'
            W = W - (W*eta*eta'*W)/(eta'*W*eta) + (s*s')/(s'*eta);
        case 'bfgs'
            A1 = W*eta*s';
            W = W - (1/(eta'*s))*(A1+A1') + (1+(eta'*W*eta)/(eta'*s))/(eta'*s)*(s*s');
    end
    theta = th1;  g = g1;
    F(end+1) = logi_loss(theta,X1,y);
    Gn(end+1) = g'*g;  K = K+1;
end
tm = toc;
end

function [L,D,modify] = modifiedCholesky(H,beta,delta)
%% 修正 Cholesky 分解（教材 7.2.2 节）
n = size(H,1);
L = eye(n);  D = zeros(n,n);  C = zeros(n,n);  modify = 0;
for j = 1:n
    for i = j:n
        C(i,j) = H(i,j);
        for s = 1:j-1
            C(i,j) = C(i,j) - D(s,s)*L(i,s)*L(j,s);
        end
    end
    if j < n, thet = max(abs(C(j+1:n,j))); else, thet = 0; end
    m1 = max((thet^2)/(beta^2),delta);
    if C(j,j) > m1
        D(j,j) = C(j,j);
    else
        D(j,j) = max(abs(C(j,j)),m1);  modify = 1;
    end
    for i = j+1:n
        L(i,j) = C(i,j)/D(j,j);
    end
end
end

%% ==================== 二次正交距离回归 ====================

function b = quadLS(x,y)
%% 二次多项式的最小二乘估计
A = [ones(numel(x),1), x(:), x(:).^2];
b = A\y(:);
end

function [gradJ,J] = odr_gradJ(theta,x,y)
%% ODR 目标函数及其梯度，theta=[b(3); delta(N)]
N = numel(x);  b = theta(1:3);  dl = theta(4:N+3);
xc = x(:) + dl;
e  = b(1) + b(2)*xc + b(3)*xc.^2 - y(:);
J  = 0.5*(e'*e) + 0.5*(dl'*dl);
db = [sum(e); sum(e.*xc); sum(e.*xc.^2)];
dd = e.*(2*b(3)*xc + b(2)) + dl;
gradJ = [db; dd];
end

function [b,dl,J,K,Jhist] = quadODR_BFGS(x,y,b0)
%% 用 BFGS 求解二次正交距离回归
N = numel(x);
theta = [b0(:); zeros(N,1)];
[g,J] = odr_gradJ(theta,x,y);  Gn = g'*g;
Jhist = J;  K = 0;  tol = 1e-10;  kmax = 3000;
th1 = theta + 0.01*g;  s = th1-theta;
[g1,~] = odr_gradJ(th1,x,y);  eta = g1-g;
W = ((eta'*s)/(eta'*eta))*eye(numel(theta));
while Gn > tol && K < kmax
    dd = -W*g;
    if g'*dd >= 0, dd = -g; W = eye(numel(theta)); end
    dphi = @(a) odr_dphi(theta+a*dd,dd,x,y);
    a = ls_bisect(dphi,1);
    th1 = theta + a*dd;
    [g1,J1] = odr_gradJ(th1,x,y);
    s = th1-theta;  eta = g1-g;
    A1 = W*eta*s';
    W = W - (1/(eta'*s))*(A1+A1') + (1+(eta'*W*eta)/(eta'*s))/(eta'*s)*(s*s');
    theta = th1;  g = g1;  J = J1;  Gn = g'*g;  K = K+1;
    Jhist(end+1) = J;
end
b  = theta(1:3);  dl = theta(4:N+3);
end

function v = odr_dphi(theta,dd,x,y)
[g,~] = odr_gradJ(theta,x,y);
v = g'*dd;
end

function a = ls_bisect(dphi,a0)
%% 二分法精确线搜索
lo = 0;  hi = max(a0,1e-6);
while dphi(hi) < 0
    hi = 2*hi;
    if hi > 1e8, break; end
end
for it = 1:200
    mid = (lo+hi)/2;
    if dphi(mid) < 0, lo = mid; else, hi = mid; end
    if hi-lo < 1e-12*max(1,hi), break; end
end
a = (lo+hi)/2;
end
