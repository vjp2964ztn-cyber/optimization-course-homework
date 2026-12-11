function run_ch10()
%% ================================================================
%% 第10章  L1 正则化问题（LASSO）的算法仿真
%%   实验1  LASSO：ISTA（固定步长/自适应步长）、FISTA、坐标下降、ADMM
%%   实验2  正则化路径（解的稀疏性随 lambda 的变化）
%%   实验3  L1 趋势滤波（Boyd 的 l1_tf）：分段线性信号的去噪
%% 运行方法：在 MATLAB 命令行输入  run_ch10
%% ================================================================
clc; close all;
here = fileparts(mfilename('fullpath'));
figdir = fullfile(here,'fig');
if ~exist(figdir,'dir'), mkdir(figdir); end
set(0,'DefaultAxesFontName','SimHei','DefaultTextFontName','SimHei', ...
      'DefaultAxesFontSize',10);
rng(10);

%% ================= 实验1：LASSO =================
m = 50;  n = 100;  snnz = 10;             % 50个样本，100个变量，10个非零真值
X = randn(m,n)/sqrt(m);
idx = randperm(n,snnz);
theta_true = zeros(n,1);
theta_true(idx) = 2*(2*rand(snnz,1)-1);
y = X*theta_true + 0.05*randn(m,1);

lmax = max(abs(X'*y));
lambda = 0.1*lmax;
L = norm(X)^2;                            % Lipschitz 常数
f = @(t) 0.5*norm(X*t-y)^2 + lambda*norm(t,1);

fprintf('========== 实验1：LASSO  min 1/2||X*theta-y||^2 + lambda||theta||_1 ==========\n');
fprintf('样本数 m=%d，变量数 n=%d，真实非零个数=%d，lambda_max=%.4f，取 lambda=%.4f\n\n', ...
        m,n,snnz,lmax,lambda);

kmax = 3000;  tolrel = 1e-6;
[t1,F1,K1,T1] = ista_fixed(X,y,lambda,L,kmax);
[t2,F2,K2,T2] = ista_adaptive(X,y,lambda,kmax);
[t3,F3,K3,T3] = fista(X,y,lambda,L,kmax);
[t4,F4,K4,T4] = coorddesc(X,y,lambda,kmax);
[t5,F5,K5,T5] = admm_lasso(X,y,lambda,kmax);

% 以所有算法中得到的最好目标值为参照
fbest = min([F1(end),F2(end),F3(end),F4(end),F5(end)]);
names = {'ISTA（固定步长）','ISTA（自适应步长）','FISTA','坐标下降','ADMM'};
TH = {t1,t2,t3,t4,t5};  FF = {F1,F2,F3,F4,F5};
KK = [K1 K2 K3 K4 K5];  TT = [T1 T2 T3 T4 T5];

fprintf('%-18s %8s %10s %14s %10s %10s\n', ...
        '算法','迭代次数','CPU时间(s)','目标函数值','非零个数','相对误差');
fprintf('%s\n',repmat('-',1,78));
for i = 1:numel(names)
    nnz_i = sum(abs(TH{i}) > 1e-6);
    relerr = norm(TH{i}-theta_true)/norm(theta_true);
    fprintf('%-18s %8d %10.3f %14.6f %10d %10.3e\n', ...
            names{i},KK(i),TT(i),FF{i}(end),nnz_i,relerr);
    % 达到相对精度 1e-6 所需的迭代次数
    kk = find((FF{i}-fbest) <= tolrel*max(abs(fbest),1), 1);
    if isempty(kk), kk = NaN; end
    fprintf('   达到 |f-f*| <= 1e-6*|f*| 所需迭代次数：%d\n',kk-1);
end
supp = abs(theta_true) > 0;
fprintf('\n支撑集恢复情况（|theta_i|>1e-6 视为非零）：\n');
for i = 1:numel(names)
    sp = abs(TH{i}) > 1e-6;
    fprintf('  %-18s 正确识别 %2d/%2d，误报 %2d 个\n', ...
            names{i},sum(sp & supp),sum(supp),sum(sp & ~supp));
end

% ---------------- 图10-1：目标函数值收敛曲线 ----------------
C   = fig_pal();
mk  = {'o','s','^','d','v'};
lst = {'-','-','--','-.','-'};
h1  = fig_style('ch10-实验1a',1000,620);  hold on;
for i = 1:numel(names)
    kv = 0:KK(i);  kv(kv==0) = 0.5;   % 对数轴不能含 0
    semilogx(kv,max(FF{i}-fbest,1e-16),'Color',C(i,:),'LineStyle',lst{i}, ...
             'Marker',mk{i},'MarkerSize',3,'MarkerFaceColor',C(i,:),'LineWidth',1.6);
end
set(gca,'XScale','log','YScale','log');
xlabel('迭代次数 k（对数刻度）');  ylabel('f(\theta_k)-f^*');
title('图10-1  LASSO 问题中各算法的收敛过程');
lgd1 = legend(names,'Orientation','horizontal','NumColumns',3,'Box','off');
try
    lgd1.Layout.Tile = 'south';
catch
    set(lgd1,'Location','southoutside');
end
fig_save(h1,fullfile(figdir,'ch10_1_lasso_conv.png'));

% ---------------- 图10-2：稀疏恢复结果（三维并排） ----------------
h2 = fig_style('ch10-实验1b',1000,640);
ax = axes(h2);  hold(ax,'on');
stem3(ax,1:n,3*ones(1,n),theta_true','Color',[0.35 0.35 0.35], ...
      'MarkerSize',3,'LineWidth',1.0,'DisplayName','真实系数');
stem3(ax,1:n,ones(1,n),t3','Color',C(4,:), ...
      'MarkerSize',3,'LineWidth',1.0,'DisplayName','FISTA 估计');
set(ax,'YTick',[1 3],'YTickLabel',{'FISTA 估计','真实系数'},'YLim',[0.3 3.7]);
set(ax,'PlotBoxAspectRatio',[3.4 1 1.15]);
xlim(ax,[0 n+1]);
xlabel('变量序号 i');  ylabel('');  zlabel('\theta_i');
view(ax,[-14 18]);  grid(ax,'on');  box(ax,'off');
title('图10-2  LASSO 的稀疏恢复结果（灰：真值；红：FISTA 估计）');
legend(ax,'Location','northeast','Box','off');
fig_save(h2,fullfile(figdir,'ch10_2_lasso_sparse.png'));

%% ================= 实验2：正则化路径 =================
fprintf('\n========== 实验2：正则化路径 ==========\n');
nlam = 40;
lams = logspace(log10(lmax),log10(0.02*lmax),nlam);
NNZ = zeros(1,nlam);  THPATH = zeros(n,nlam);
th = zeros(n,1);
for i = 1:nlam
    th = fista_warm(X,y,lams(i),L,th,300);
    THPATH(:,i) = th;
    NNZ(i) = sum(abs(th) > 1e-8);
end
fprintf('lambda 从 %.4f 减小到 %.4f 时，非零系数个数由 %d 增加到 %d\n', ...
        lams(1),lams(end),NNZ(1),NNZ(end));

% ---------------- 图10-3：稀疏度曲线 + 三维正则化路径 ----------------
h3 = fig_style('ch10-实验2',1060,620);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');

nexttile;
semilogx(lams,NNZ,'-o','Color',C(1,:),'MarkerSize',4,'MarkerFaceColor',C(1,:), ...
         'LineWidth',1.8);
set(gca,'XDir','reverse');
xlabel('正则化参数 \lambda');  ylabel('非零系数个数');
title('(a) 稀疏度随 \lambda 的变化');

nexttile;  ax = gca;  hold(ax,'on');
cmap = interp1([0;1],[0.80 0.22 0.18; 0.12 0.35 0.75],linspace(0,1,nlam)');
for i = 1:2:nlam
    plot3(ax,1:n,log10(lams(i))*ones(1,n),THPATH(:,i)','-', ...
          'Color',cmap(i,:),'LineWidth',1.3);
end
set(ax,'ZGrid','on');
xlabel('变量序号 i');  ylabel('log_{10}\lambda');  zlabel('\theta_i');
view(ax,[-28 20]);  grid(ax,'on');  box(ax,'off');
title('(b) 正则化路径（三维，红→蓝：\lambda 由大到小）');
fig_save(h3,fullfile(figdir,'ch10_3_lasso_path.png'));

%% ================= 实验3：L1 趋势滤波 =================
fprintf('\n========== 实验3：L1 趋势滤波（l1 trend filtering） ==========\n');
N = 200;
tt = linspace(0,1,N)';
xk = [0 0.28 0.55 0.78 1]';  vk = [0 2.0 0.4 2.8 1.2]';
xtrue = interp1(xk,vk,tt,'linear');
ynois = xtrue + 0.35*randn(N,1);
fprintf('信号长度 N=%d，噪声标准差 0.35，真实信号为分段线性（内部折点 3 个）\n',N);

lamTF = [0.2 2 20];
h4 = fig_style('ch10-实验3',1020,760);
tiledlayout(3,1,'Padding','compact','TileSpacing','compact');
for i = 1:numel(lamTF)
    xf = l1tf(ynois,lamTF(i),50,3000);
    d2 = diff(xf,2);
    knot = find(abs(d2) > 0.05) + 1;
    nknot = numel(knot);
    % 把折点个数打印到控制台（原来只写在图标题里，无法核对）
    if nknot > 0
        fprintf(['  lambda=%5.2f：检测到 %d 个折点，位置 t = %s\n'], ...
                lamTF(i),nknot,mat2str(round(tt(knot)'*1000)/1000));
    else
        fprintf('  lambda=%5.2f：未检测到折点\n',lamTF(i));
    end
    ax = nexttile;  hold(ax,'on');
    plot(ax,tt,ynois,'-','Color',[0.84 0.84 0.84],'LineWidth',0.8);
    plot(ax,tt,xtrue,'--','Color',[0.30 0.30 0.30],'LineWidth',1.4);
    plot(ax,tt,xf,'-','Color',C(1,:),'LineWidth',2.2);
    if nknot > 0
        plot(ax,tt(knot),xf(knot),'v','MarkerSize',8, ...
             'MarkerFaceColor',[0.98 0.72 0.15],'MarkerEdgeColor','k','LineWidth',0.8);
    end
    ylabel('信号值');
    title(sprintf('\\lambda = %.1f：检测到 %d 个折点',lamTF(i),nknot));
    ylim(ax,[min(ynois)-0.4 max(ynois)+0.5]);
    if i == 1
        lgd4 = legend({'含噪观测','真实信号','ℓ₁ 趋势滤波','检测到的折点'}, ...
                      'Orientation','horizontal','NumColumns',4,'Box','off');
        try
            lgd4.Layout.Tile = 'north';
        catch
            set(lgd4,'Location','northoutside');
        end
    end
    if i == numel(lamTF), xlabel('t'); end
end
fig_save(h4,fullfile(figdir,'ch10_4_l1_trend_filtering.png'));

fprintf('\n第10章仿真结束，图片已保存到：%s\n',figdir);
end

%% ==================== LASSO 算法 ====================

function v = soft(v,t)
v = sign(v).*max(abs(v)-t,0);
end

function [th,F,K,tm] = ista_fixed(X,y,lambda,L,kmax)
n = size(X,2);  th = zeros(n,1);
F = 0.5*norm(X*th-y)^2 + lambda*norm(th,1);  K = 0;
tic;
while K < kmax
    th = soft(th - (1/L)*(X'*(X*th-y)), lambda/L);
    F(end+1) = 0.5*norm(X*th-y)^2 + lambda*norm(th,1);
    K = K+1;
    if K > 10 && abs(F(end)-F(end-1)) < 1e-12*max(abs(F(end)),1), break; end
end
tm = toc;
end

function [th,F,K,tm] = ista_adaptive(X,y,lambda,kmax)
%% 自适应步长（回溯）ISTA，见教材算法50
n = size(X,2);  th = zeros(n,1);
F = 0.5*norm(X*th-y)^2 + lambda*norm(th,1);  K = 0;  beta = 0.5;
tic;
while K < kmax
    s = 0.1;
    while true
        thT = soft(th - s*(X'*(X*th-y)), s*lambda);
        gh  = 0.5*norm(X*th-y)^2 + (thT-th)'*(X'*(X*th-y)) + (1/(2*s))*norm(thT-th)^2;
        if 0.5*norm(X*thT-y)^2 <= gh, break; end
        s = s*beta;
    end
    th = thT;
    F(end+1) = 0.5*norm(X*th-y)^2 + lambda*norm(th,1);
    K = K+1;
    if K > 10 && abs(F(end)-F(end-1)) < 1e-12*max(abs(F(end)),1), break; end
end
tm = toc;
end

function [th,F,K,tm] = fista(X,y,lambda,L,kmax)
n = size(X,2);  th = zeros(n,1);  thold = th;  tk = 1;
F = 0.5*norm(X*th-y)^2 + lambda*norm(th,1);  K = 0;
tic;
while K < kmax
    yk = th + ((tk-1)/tk)*(th-thold);          % Nesterov 外推
    thn = soft(yk - (1/L)*(X'*(X*yk-y)), lambda/L);
    tk1 = (1+sqrt(1+4*tk^2))/2;
    thold = th;  th = thn;  tk = tk1;
    F(end+1) = 0.5*norm(X*th-y)^2 + lambda*norm(th,1);
    K = K+1;
    if K > 10 && abs(F(end)-F(end-1)) < 1e-12*max(abs(F(end)),1), break; end
end
tm = toc;
end

function th = fista_warm(X,y,lambda,L,th0,kmax)
%% 热启动 FISTA，用于计算正则化路径
th = th0;  thold = th;  tk = 1;
for k = 1:kmax
    yk = th + ((tk-1)/tk)*(th-thold);
    thn = soft(yk - (1/L)*(X'*(X*yk-y)), lambda/L);
    tk1 = (1+sqrt(1+4*tk^2))/2;
    thold = th;  th = thn;  tk = tk1;
    if norm(th-thold) < 1e-10*max(1,norm(th)), break; end
end
end

function [th,F,K,tm] = coorddesc(X,y,lambda,kmax)
%% 循环坐标下降法（软阈值更新）
[m,n] = size(X);  th = zeros(n,1);
nrm = sum(X.^2,1)';                        % 每一列的平方和
r = y;                                     % 残差 r = y - X*th
F = 0.5*norm(r)^2 + lambda*norm(th,1);  K = 0;
tic;
while K < kmax
    for j = 1:n
        rho = X(:,j)'*r + nrm(j)*th(j);
        thn = soft(rho,lambda)/nrm(j);
        r = r - X(:,j)*(thn-th(j));
        th(j) = thn;
    end
    F(end+1) = 0.5*norm(r)^2 + lambda*norm(th,1);
    K = K+1;
    if K > 10 && abs(F(end)-F(end-1)) < 1e-12*max(abs(F(end)),1), break; end
end
tm = toc;
end

function [th,F,K,tm] = admm_lasso(X,y,lambda,kmax)
%% ADMM 求解 LASSO
[m,n] = size(X);
rho = 1.0;
Rf = chol(X'*X + rho*eye(n));              % 预分解，每次迭代只做两次回代
th = zeros(n,1);  z = th;  u = th;
F = 0.5*norm(X*th-y)^2 + lambda*norm(th,1);  K = 0;
tic;
while K < kmax
    th = Rf\(Rf'\(X'*y + rho*(z-u)));      % theta 更新
    zold = z;
    z = soft(th+u, lambda/rho);            % z 更新（软阈值）
    u = u + th - z;                        % 对偶变量更新
    F(end+1) = 0.5*norm(X*th-y)^2 + lambda*norm(th,1);
    K = K+1;
    if K > 10 && abs(F(end)-F(end-1)) < 1e-12*max(abs(F(end)),1), break; end
    if norm(z-zold) < 1e-12*max(1,norm(z)), break; end
end
tm = toc;
end

%% ==================== L1 趋势滤波 ====================

function x = l1tf(y,lambda,rho,kmax)
%% 用 ADMM 求解  min 1/2||x-y||^2 + lambda*||Dx||_1，D 为二阶差分矩阵
%% rho 为 ADMM 罚参数，取 50 时对 lambda=0.2~20 都能稳定收敛
N = numel(y);
D = diff(speye(N),2);                      % 二阶差分矩阵（N-2 行）
M = speye(N) + rho*(D'*D);
Rf = chol(M);
z = D*y;  u = zeros(N-2,1);
x = y;
for k = 1:kmax
    x = Rf\(Rf'\(y + rho*D'*(z-u)));
    z = soft(D*x+u, lambda/rho);
    u = u + D*x - z;
    if k > 5 && norm(D*x-z) < 1e-9*max(1,norm(D*x)), break; end
end
end
