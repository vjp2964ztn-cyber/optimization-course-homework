function run_ch6()
%% ================================================================
%% 第6章  无约束优化问题的一阶算法仿真
%%   实验1  严格凸二次函数：固定步长梯度法 / 精确线搜索梯度法 / 共轭梯度法
%%   实验2  条件数对梯度法收敛速度的影响
%%   实验3  Rosenbrock 函数：梯度法与共轭梯度法（PRP）
%% 运行方法：在 MATLAB 命令行输入  run_ch6
%% 输出：命令行打印数值结果，fig 文件夹下保存图片
%% ================================================================
clc; close all;
here = fileparts(mfilename('fullpath'));
figdir = fullfile(here,'fig');
if ~exist(figdir,'dir'), mkdir(figdir); end
set(0,'DefaultAxesFontName','SimHei','DefaultTextFontName','SimHei', ...
      'DefaultAxesFontSize',10);
rng(2024);

%% ================= 实验1：严格凸二次函数 =================
n = 50;  kappa = 1e2;
[Q,~] = qr(randn(n));                       % 随机正交矩阵
lam   = logspace(0,log10(kappa),n)';        % 特征值 1 ~ kappa
H = Q*diag(lam)*Q';  H = (H+H')/2;          % 对称正定矩阵
g = randn(n,1);
fq = @(x) 0.5*x'*H*x - g'*x;
xs = H\g;  fstar = fq(xs);                  % 精确最优解
Lmax = max(lam);  mumin = min(lam);
x0 = zeros(n,1);  tol = 1e-6;

fprintf('================ 实验1：二次函数 min 1/2*x''Hx-g''x ================\n');
fprintf('维数 n=%d，cond(H)=%.0f，L=%.4f，mu=%.4f，最优值 f*=%.6f\n\n', ...
        n,kappa,Lmax,mumin,fstar);

FL = {};  KL = [];  leg = {};
for c = [0.1 0.5 1.0 1.9]
    [F,Gn,K] = gd_fixed(H,g,c/Lmax,x0,tol,6000);
    FL{end+1} = F;  KL(end+1) = K;
    leg{end+1} = sprintf('固定步长 s=%.1f/L',c);
    fprintf('固定步长梯度法(s=%.1f/L)：迭代 %4d 次，||grad f||=%.2e，f-f*=%.2e\n', ...
            c,K,Gn(end),F(end)-fstar);
end

[F,Gn,K] = gd_exact(H,g,x0,tol,6000);
FL{end+1} = F;  KL(end+1) = K;  leg{end+1} = '精确线搜索梯度法';
fprintf('精确线搜索梯度法      ：迭代 %4d 次，||grad f||=%.2e，f-f*=%.2e\n',K,Gn(end),F(end)-fstar);

[F,Gn,K] = cg_quad(H,g,x0,tol,6000);
FL{end+1} = F;  KL(end+1) = K;  leg{end+1} = '共轭梯度法(FR)';
fprintf('共轭梯度法(FR)        ：迭代 %4d 次，||grad f||=%.2e，f-f*=%.2e\n',K,Gn(end),F(end)-fstar);
fprintf('（理论：CG 对 n 维二次函数至多 n=%d 步得到精确最优解）\n',n);

%% ---------------- 图6-1：二次函数上的收敛过程 ----------------
C   = fig_pal();
mk  = {'o','s','^','d','v','>','p'};
lst = {'-','-','-','-','--','-.','-'};
h1  = fig_style('ch6-实验1',1020,620);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');

nexttile; hold on;
for i = 1:numel(FL)
    kv = 0:KL(i);  kv(kv==0) = 0.5;          % 0 在对数轴上无定义，起点取 0.5
    semilogx(kv,max(FL{i}-fstar,1e-16),'Color',C(i,:),'LineStyle',lst{i}, ...
             'Marker',mk{i},'MarkerSize',3,'MarkerFaceColor',C(i,:),'LineWidth',1.5);
end
set(gca,'XScale','log','YScale','log');
xlabel('迭代次数 k（对数刻度）');  ylabel('f(x_k)-f^*');
title('(a) 完整迭代过程');

nexttile; hold on;
for i = 1:numel(FL)
    kk = min(KL(i),60);
    plot(0:kk,max(FL{i}(1:kk+1)-fstar,1e-16),'Color',C(i,:),'LineStyle',lst{i}, ...
         'Marker',mk{i},'MarkerSize',3,'MarkerFaceColor',C(i,:),'LineWidth',1.5);
end
set(gca,'XScale','log','YScale','log');  xlim([0 60]);
xlabel('迭代次数 k');  ylabel('f(x_k)-f^*');
title('(b) 前 60 步放大：CG 的 n 步终止性');

lgd1 = legend(leg,'Orientation','horizontal','NumColumns',4,'Box','off');
try
    lgd1.Layout.Tile = 'south';
catch
    set(lgd1,'Location','southoutside');
end
fig_save(h1,fullfile(figdir,'ch6_1_quadratic.png'));

%% 发散情形：步长取 2.5/L（超过 2/L 的上界）
fprintf('\n[补充] 取步长 s=2.5/L（已超过稳定性上界 2/L=%.4f）：\n',2/Lmax);
x = x0;  k = 0;  Flog = fq(x);
while k < 200 && abs(fq(x)) < 1e12
    x = x - 2.5/Lmax*(H*x-g);  k = k+1;  Flog(end+1) = fq(x);
end
fprintf('  迭代 %d 次后 f=%.3e，||x||=%.3e，迭代点列发散\n',k,Flog(end),norm(x));

%% ================= 实验2：条件数的影响 =================
fprintf('\n================ 实验2：条件数对梯度法收敛速度的影响 ================\n');
fprintf('取固定步长 s=1/L，梯度范数降到 1e-6 所需的迭代次数：\n');
h2 = fig_style('ch6-实验2',900,580);  hold on;
leg2 = {};
cnd  = [1e1 1e2 1e3 1e4];
for ii = 1:numel(cnd)
    kap  = cnd(ii);
    lam2 = logspace(0,log10(kap),n)';
    H2   = Q*diag(lam2)*Q';  H2 = (H2+H2')/2;
    xs2  = H2\g;  fst2 = 0.5*xs2'*H2*xs2 - g'*xs2;
    [F,~,K] = gd_fixed(H2,g,1/max(lam2),x0,tol,20000);
    kv = 0:K;  kv(kv==0) = 0.5;   % 对数轴不能含 0
    semilogx(kv,max(F-fst2,1e-16),'Color',C(ii,:),'Marker','o','MarkerSize',3, ...
             'MarkerFaceColor',C(ii,:),'LineWidth',1.6);
    leg2{end+1} = sprintf('cond(H)=%.0e',kap);
    fprintf('  cond(H)=%.0e：迭代 %5d 次（理论上界约 %.0f 次）\n', ...
            kap,K,kap*log(1/tol));
end
set(gca,'XScale','log','YScale','log');
xlabel('迭代次数 k（对数刻度）');  ylabel('f(x_k)-f^*');
title('图6-2  条件数对梯度法收敛速度的影响（步长 s=1/L）');
legend(leg2,'Location','southwest','Box','off');
fig_save(h2,fullfile(figdir,'ch6_2_condition.png'));

%% ================= 实验3：Rosenbrock 函数 =================
fprintf('\n================ 实验3：Rosenbrock 函数 ================\n');
fprintf('f(x)=100*(x2-x1^2)^2+(1-x1)^2，全局最优 x*=(1,1)，f*=0\n');
x0r  = [-1.2;1];
tolr = 1e-8;

[F1,G1,X1,K1] = gd_rosen_exact(x0r,tolr,20000);
[F2,G2,X2,K2] = cg_rosen_prp(x0r,tolr,20000);
fprintf('精确线搜索梯度法：迭代 %5d 次，||grad f||=%.2e，f=%.3e，x=(%.6f,%.6f)\n', ...
        K1,G1(end),F1(end),X1(1,end),X1(2,end));
fprintf('共轭梯度法(PRP)  ：迭代 %5d 次，||grad f||=%.2e，f=%.3e，x=(%.6f,%.6f)\n', ...
        K2,G2(end),F2(end),X2(1,end),X2(2,end));

%% 图6-3：三维曲面 + 迭代路径 + 底面投影
h3 = fig_style('ch6-实验3',1040,720);
ax = axes(h3);  hold(ax,'on');
[Xg,Yg] = meshgrid(linspace(-1.6,1.6,130),linspace(-0.6,2.2,130));
Zg = 100*(Yg-Xg.^2).^2 + (1-Xg).^2;
Zl = log10(1+Zg);                                   % 压缩动态范围，便于观察
hSurf = surf(ax,Xg,Yg,Zl,'EdgeColor','none','FaceAlpha',0.30);
hSurf.DisplayName = 'f 曲面（半透明）';
shading interp;
colormap(ax,parula(256));

zb   = -1.0;                                        % 底面高度（盒底）
z1   = log10(1+max(F1,0));
z2   = log10(1+max(F2,0));
% 梯度法有 2e4 步：逐点连线会在谷底糊成一片、并把 CG 的折线整个盖住，
% 故按等间隔抽稀到约 80 个节点；共轭梯度法只有 24 步，全部节点保留。
i1 = unique([1:max(1,ceil(numel(F1)/80)):numel(F1), numel(F1)]);
i2 = unique([1:max(1,ceil(numel(F2)/30)):numel(F2), numel(F2)]);
% 两条路径的竖向抬升量不同（CG 抬高 0.55），否则二者在谷底完全重合
off1 = 0.10;   off2 = 0.55;

% --- 底面投影：蓝虚线 = 梯度法，红点线 = 共轭梯度法 ---
hP1 = plot3(ax,X1(1,i1),X1(2,i1),zb*ones(1,numel(i1)),'--', ...
            'Color',[0.04 0.28 0.72],'LineWidth',1.1);
hP1.DisplayName = '梯度法（底面投影）';
hP2 = plot3(ax,X2(1,i2),X2(2,i2),zb*ones(1,numel(i2)),':', ...
            'Color',[0.86 0.16 0.12],'LineWidth',1.8);
hP2.DisplayName = '共轭梯度法（底面投影）';

% --- 曲面上方的迭代路径：细线 = 梯度法（贴曲面），粗线 = 共轭梯度法（抬高） ---
hL1 = plot3(ax,X1(1,i1),X1(2,i1),z1(i1)+off1,'-', ...
            'Color',[0.04 0.28 0.72],'LineWidth',1.3);
hL1.DisplayName = sprintf('梯度法（%d 步，抽稀显示）',K1);
plot3(ax,X1(1,i1),X1(2,i1),z1(i1)+off1,'o','MarkerSize',3.2, ...
      'MarkerFaceColor',[0.04 0.28 0.72],'MarkerEdgeColor','none','HandleVisibility','off');
hL2 = plot3(ax,X2(1,i2),X2(2,i2),z2(i2)+off2,'-', ...
            'Color',[0.86 0.16 0.12],'LineWidth',2.6);
hL2.DisplayName = sprintf('共轭梯度法 PRP（%d 步，逐点标记）',K2);
plot3(ax,X2(1,i2),X2(2,i2),z2(i2)+off2,'o','MarkerSize',4.2, ...
      'MarkerFaceColor',[0.86 0.16 0.12],'MarkerEdgeColor','k','LineWidth',0.4, ...
      'HandleVisibility','off');

% --- 起点（白色方块）与最优点 ---
plot3(ax,X1(1,1),X1(2,1),zb,'s','MarkerSize',7,'MarkerFaceColor','w', ...
      'MarkerEdgeColor','k','LineWidth',1.0,'HandleVisibility','off');
hOpt = plot3(ax,1,1,0.06,'p','MarkerSize',20,'MarkerFaceColor',[0.98 0.80 0.15], ...
             'MarkerEdgeColor','k','LineWidth',1.2);
hOpt.DisplayName = '最优点 (1,1)';

xlim(ax,[-1.6 1.6]);  ylim(ax,[-0.6 2.2]);  zlim(ax,[zb 3.2]);
xlabel('x_1');  ylabel('x_2');  zlabel('log_{10}(1+f)');
view(ax,[-38 46]);  grid(ax,'on');  box(ax,'off');
set(ax,'SortMethod','childorder');   % 最后设置：后画的路径始终压在曲面之上，不被遮挡
title('图6-3  Rosenbrock 函数曲面与迭代路径（底面细线为投影）');
legend(ax,'Location','northeast','Box','off','FontSize',8);   % 按 DisplayName 生成图例
fig_save(h3,fullfile(figdir,'ch6_3_rosenbrock.png'));

%% 图6-4：目标函数值的下降过程
h4 = fig_style('ch6-实验4',900,580);  hold on;
kv = 0:K1;  kv(kv==0) = 0.5;   % 对数轴不能含 0
semilogx(kv,max(F1,1e-16),'-','Color',C(1,:),'LineWidth',1.8);
kv = 0:K2;  kv(kv==0) = 0.5;   % 对数轴不能含 0
semilogx(kv,max(F2,1e-16),'-','Color',C(4,:),'LineWidth',1.8);
set(gca,'XScale','log','YScale','log');
xlabel('迭代次数 k（对数刻度）');  ylabel('f(x_k)');
title('图6-4  Rosenbrock 函数上目标函数值的下降过程');
legend({'梯度法（精确线搜索）','共轭梯度法（PRP）'},'Location','southwest','Box','off');
fig_save(h4,fullfile(figdir,'ch6_4_rosen_conv.png'));

fprintf('\n第6章仿真结束，图片已保存到：%s\n',figdir);
end

%% ==================== 以下为局部函数 ====================

function [F,Gn,K] = gd_fixed(H,g,s,x0,tol,kmax)
%% 固定步长梯度法（二次函数）
x = x0;  F = 0.5*x'*H*x-g'*x;  Gn = norm(H*x-g);  K = 0;
while Gn(end) > tol && K < kmax
    x = x - s*(H*x-g);
    F(end+1) = 0.5*x'*H*x-g'*x;  Gn(end+1) = norm(H*x-g);  K = K+1;
    if ~isfinite(F(end)) || F(end) > 1e12, break; end
end
end

function [F,Gn,K] = gd_exact(H,g,x0,tol,kmax)
%% 精确线搜索梯度法（二次函数，二分法线搜索）
x = x0;  F = 0.5*x'*H*x-g'*x;  Gn = norm(H*x-g);  K = 0;
while Gn(end) > tol && K < kmax
    d = -(H*x-g);
    dphi = @(a) d'*(H*(x+a*d)-g);
    a = ls_bisect(dphi,1);
    x = x + a*d;
    F(end+1) = 0.5*x'*H*x-g'*x;  Gn(end+1) = norm(H*x-g);  K = K+1;
end
end

function [F,Gn,K] = cg_quad(H,g,x0,tol,kmax)
%% 共轭梯度法（二次函数，FR 公式，精确线搜索）
x = x0;  eta = H*x-g;  d = -eta;
F = 0.5*x'*H*x-g'*x;  Gn = norm(eta);  K = 0;
while Gn(end) > tol && K < kmax
    a = -(d'*eta)/(d'*H*d);            % 二次函数的精确步长
    x = x + a*d;
    eta1 = H*x-g;
    b = (eta1'*eta1)/(eta'*eta);       % FR 公式
    d = -eta1 + b*d;
    eta = eta1;
    F(end+1) = 0.5*x'*H*x-g'*x;  Gn(end+1) = norm(eta);  K = K+1;
end
end

function [F,Gn,X,K] = gd_rosen_exact(x0,tol,kmax)
%% 精确线搜索梯度法（Rosenbrock 函数）
x = x0;  F = rosen(x);  Gn = norm(rosen_grad(x));  X = x;  K = 0;
while Gn(end) > tol && K < kmax
    d = -rosen_grad(x);
    dphi = @(a) rosen_grad(x+a*d)'*d;
    a = ls_bisect(dphi,1);
    if a < 1e-14, break; end
    x = x + a*d;
    F(end+1) = rosen(x);  Gn(end+1) = norm(rosen_grad(x));  X(:,end+1) = x;  K = K+1;
end
end

function [F,Gn,X,K] = cg_rosen_prp(x0,tol,kmax)
%% 共轭梯度法（PRP 公式 + 精确线搜索）
x = x0;  gr = rosen_grad(x);  d = -gr;
F = rosen(x);  Gn = norm(gr);  X = x;  K = 0;
while Gn(end) > tol && K < kmax
    dphi = @(a) rosen_grad(x+a*d)'*d;
    a = ls_bisect(dphi,1);
    if a < 1e-14, break; end
    x1 = x + a*d;  gr1 = rosen_grad(x1);
    b = max(0,(gr1-gr)'*gr1/(gr'*gr));          % PRP，负值截断为 0
    d = -gr1 + b*d;
    if gr1'*d >= 0, d = -gr1; end               % 保证下降方向
    x = x1;  gr = gr1;
    F(end+1) = rosen(x);  Gn(end+1) = norm(gr);  X(:,end+1) = x;  K = K+1;
end
end

function f = rosen(x)
f = 100*(x(2)-x(1)^2)^2 + (1-x(1))^2;
end

function g = rosen_grad(x)
g = [-400*x(1)*(x(2)-x(1)^2) - 2*(1-x(1));
      200*(x(2)-x(1)^2)];
end

function a = ls_bisect(dphi,a0)
%% 二分法精确线搜索：求 phi'(a)=0 的根（要求 phi 沿搜索方向为凸）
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
