function run_ch9()
%% ================================================================
%% 第9章  内点法与支持向量机
%%   实验1  对数障碍内点法求解不等式约束二次规划（中心路径）
%%   实验2  线性可分支持向量机（算法47：主-对偶内点法）
%%   实验3  线性不可分支持向量机（算法48：软间隔，0<=lambda<=c）
%%   实验4  初始点不可行的等式约束牛顿法（算法44）
%% 运行方法：在 MATLAB 命令行输入  run_ch9
%% ================================================================
clc; close all;
here = fileparts(mfilename('fullpath'));
figdir = fullfile(here,'fig');
if ~exist(figdir,'dir'), mkdir(figdir); end
set(0,'DefaultAxesFontName','SimHei','DefaultTextFontName','SimHei', ...
      'DefaultAxesFontSize',10);
rng(9);

%% ================= 实验1：对数障碍内点法 =================
fprintf('========== 实验1：对数障碍内点法  min 1/2 x''Gx+q''x  s.t. Ax<=b ==========\n');
G = 2*eye(2);  q = [-2;-5];
A = [-1  2;
      1  1;
      1 -2;
     -1  0;
      0 -1];
b = [2;6;2;0;0];
x0 = [0.5;0.5];                       % 严格可行初始点

[xb,CP,CV,Gap,KN] = barrierQP(G,q,A,b,x0,100,5,1e-6);
fprintf('内点法最优解 x* = (%.6f, %.6f)，f* = %.6f\n',xb(1),xb(2),0.5*xb'*G*xb+q'*xb);
fprintf('外迭代 %d 次，最后一次内层牛顿迭代 %d 步，最终对偶间隙 %.2e\n', ...
        numel(CV),KN(end),Gap(end));
fprintf('与第8章有效集法结果 (1.4, 1.7) 对比：误差 %.2e\n',norm(xb-[1.4;1.7]));

% ---------------- 图9-1：三维目标函数曲面 + 中心路径 ----------------
C = fig_pal();
V = [];
for i = 1:size(A,1)
    for j = i+1:size(A,1)
        M = [A(i,:);A(j,:)];
        if abs(det(M)) > 1e-10
            p = M\[b(i);b(j)];
            if all(A*p <= b+1e-9), V = [V p]; end
        end
    end
end
Kk = convhull(V(1,:),V(2,:));

h1 = fig_style('ch9-实验1a',1040,720);
ax = axes(h1);  hold(ax,'on');
[Xg,Yg] = meshgrid(linspace(-0.2,3,140),linspace(-0.2,3,140));
Zg = 0.5*(G(1,1)*Xg.^2+2*G(1,2)*Xg.*Yg+G(2,2)*Yg.^2) + q(1)*Xg+q(2)*Yg;
surf(ax,Xg,Yg,Zg,'EdgeColor','none','FaceAlpha',0.34);   % 半透明，路径可透出
shading interp;
colormap(ax,parula(256));

zb = 0.5*xb'*G*xb+q'*xb - 0.45;   % 可行域贴着最优点高度画
patch(ax,V(1,Kk),V(2,Kk),zb*ones(1,numel(Kk)),[0.30 0.55 0.85], ...
      'FaceAlpha',0.30,'EdgeColor',[0.18 0.40 0.72],'LineWidth',1.6);

zcp = 0.5*(G(1,1)*CP(1,:).^2 + 2*G(1,2)*CP(1,:).*CP(2,:) ...
         + G(2,2)*CP(2,:).^2) + q(1)*CP(1,:) + q(2)*CP(2,:);
plot3(ax,CP(1,:),CP(2,:),zcp+0.55,'-o','Color',[0.04 0.28 0.72], ...
      'MarkerSize',7,'MarkerFaceColor',[0.35 0.55 0.92],'MarkerEdgeColor','w','LineWidth',2.8);
fstar9 = 0.5*xb'*G*xb+q'*xb;
plot3(ax,xb(1),xb(2),fstar9+0.55,'p','MarkerSize',22, ...
      'MarkerFaceColor',[0.98 0.80 0.15],'MarkerEdgeColor','k','LineWidth',1.2);
plot3(ax,CP(1,1),CP(2,1),zcp(1)+0.62,'o','MarkerSize',9, ...
      'MarkerFaceColor',[0.15 0.15 0.15],'MarkerEdgeColor','w','LineWidth',1);
text(ax,CP(1,1),CP(2,1),zcp(1)+1.15,'x_0','FontSize',12);

xlabel('x_1');  ylabel('x_2');  zlabel('f(x)');
view(ax,[-32 50]);  grid(ax,'on');  box(ax,'off');
title('图9-1  对数障碍内点法的中心路径（曲面为 f(x)）');
legend({'f(x) 曲面','可行域','中心点序列','最优点'},'Location','northeast','Box','off');
fig_save(h1,fullfile(figdir,'ch9_1_central_path.png'));

% ---------------- 图9-2：对偶间隙与目标函数值 ----------------
h2 = fig_style('ch9-实验1b',1000,520);
tiledlayout(1,2,'Padding','compact','TileSpacing','compact');
nexttile;
semilogy(1:numel(Gap),Gap,'-o','Color',C(1,:),'MarkerSize',5, ...
         'MarkerFaceColor',C(1,:),'LineWidth',1.8);
xlabel('外迭代次数');  ylabel('对偶间隙 m\cdot s');
title('(a) 对偶间隙的下降');
nexttile;
plot(1:numel(CV),CV,'-s','Color',C(4,:),'MarkerSize',5, ...
     'MarkerFaceColor',C(4,:),'LineWidth',1.8);
xlabel('外迭代次数');  ylabel('f(x)');
title('(b) 目标函数值');
sgtitle('图9-2  对数障碍内点法的收敛过程（对偶间隙 m\cdot s 与目标函数值）');
fig_save(h2,fullfile(figdir,'ch9_2_barrier_conv.png'));

%% ================= 实验2：线性可分 SVM =================
fprintf('\n========== 实验2：线性可分支持向量机 ==========\n');
N = 20;
Xp = [2;2] + 0.7*randn(2,N);
Xm = [-2;-2] + 0.7*randn(2,N);
X  = [Xp, Xm];
y  = [ones(N,1); -ones(N,1)];
[lam1,w1,b1,inf1] = svm_separable(X,y);
S1 = find(lam1 > 1e-5*max(lam1));         % 相对阈值分离支持向量
mg = y.*(X'*w1+b1);                        % 各样本的“函数间隔”
fprintf('支持向量个数 = %d（共 %d 个样本），其中正类 %d、负类 %d\n', ...
        numel(S1),2*N,sum(y(S1)>0),sum(y(S1)<0));
fprintf('分离超平面：%.4f*x1 + %.4f*x2 + %.4f = 0\n',w1(1),w1(2),b1);
fprintf('间隔宽度 2/||w|| = %.4f，||w|| = %.4f\n',2/norm(w1),norm(w1));
fprintf('内点法：外迭代 %d 次，牛顿步 %d 次，最终障碍参数 s = %.1e\n', ...
        inf1.outer,inf1.newton,inf1.s);
fprintf('最小间隔 min_i y_i(w''x_i+b) = %.6f（最优解应恰为 1.000000）\n',min(mg));
fprintf('训练集误分类数 = %d，违反间隔约束的样本数 = %d\n', ...
        sum(sign(X'*w1+b1)~=y), sum(mg < 1-1e-6));
if min(mg) < 1-1e-4
    fprintf('*** 警告：最小间隔小于 1，内点法尚未收敛到最优解 ***\n');
end

h3 = fig_style('ch9-实验2',1040,720);
plotSVM(X,y,w1,b1,S1);
title(sprintf('图9-3  线性可分支持向量机（支持向量 %d 个，间隔 %.3f）', ...
              numel(S1),2/norm(w1)));
fig_save(h3,fullfile(figdir,'ch9_3_svm_separable.png'));

%% ================= 实验3：线性不可分 SVM =================
fprintf('\n========== 实验3：线性不可分（软间隔）支持向量机 ==========\n');
N2 = 25;  c = 10;
Xp2 = [1.5;1.5] + 1.3*randn(2,N2);
Xm2 = [-1.5;-1.5] + 1.3*randn(2,N2);
X2 = [Xp2, Xm2];
y2 = [ones(N2,1); -ones(N2,1)];
[lam2,w2,b2,inf2] = svm_nonseparable(X2,y2,c);
S2   = find(lam2 > 1e-5*c);
nSV  = inf2.nSV;
nBSV = inf2.nBSV;
fprintf('支持向量个数 = %d（其中边界支持向量 %d 个），参数 c=%.1f\n',nSV,nBSV,c);
fprintf('分离超平面：%.4f*x1 + %.4f*x2 + %.4f = 0\n',w2(1),w2(2),b2);
fprintf('间隔宽度 2/||w|| = %.4f，||w|| = %.4f\n',2/norm(w2),norm(w2));
fprintf('内点法：外迭代 %d 次，牛顿步 %d 次\n',inf2.outer,inf2.newton);
fprintf('训练集分类正确率 = %.2f%%（误分类 %d 个）\n', ...
        100*mean(sign(X2'*w2+b2)==y2), sum(sign(X2'*w2+b2)~=y2));

h4 = fig_style('ch9-实验3',1040,720);
plotSVM(X2,y2,w2,b2,S2);
title(sprintf('图9-4  软间隔支持向量机（c=%g，支持向量 %d 个）',c,nSV));
fig_save(h4,fullfile(figdir,'ch9_4_svm_nonseparable.png'));

%% ================= 实验4：初始点不可行的牛顿法 =================
fprintf('\n========== 实验4：初始点不可行的等式约束牛顿法 ==========\n');
n4 = 6;  m4 = 3;
A4 = randn(m4,n4);
xf = 0.5 + rand(n4,1);          % 一个严格可行的正向量
b4 = A4*xf;
[x4,nu4,f4,Rn,K4] = infeasibleNewton(A4,b4);
fprintf('问题：min -sum(log x_i)  s.t. Ax=b，n=%d，m=%d\n',n4,m4);
fprintf('初始点 x0=ones 不满足 Ax=b（残差 %.4f）\n',norm(A4*ones(n4,1)-b4));
fprintf('迭代 %d 次后：f=%.8f，||Ax-b||=%.2e，min(x)=%.6f\n', ...
        K4,f4,norm(A4*x4-b4),min(x4));
fprintf('KKT 残差 ||-1./x + A''nu|| = %.2e\n',norm(-1./x4+A4'*nu4));

h5 = fig_style('ch9-实验4',880,540);  hold on;
kv = 0:K4;  kv(kv==0) = 0.5;   % 对数轴不能含 0
semilogx(kv,max(Rn,1e-20),'-o','Color',C(1,:),'MarkerSize',5, ...
         'MarkerFaceColor',C(1,:),'LineWidth',1.8);
set(gca,'XScale','log','YScale','log');
xlabel('迭代次数 k（对数刻度）');  ylabel('||r(x_k,\nu_k)||^2');
title(sprintf('图9-5  不可行初始点牛顿法的残差下降（%d 次迭代）',K4));
grid on;  box off;
fig_save(h5,fullfile(figdir,'ch9_5_infeasible_newton.png'));

fprintf('\n第9章仿真结束，图片已保存到：%s\n',figdir);
end

%% ==================== 实验1：对数障碍内点法 ====================

function [x,CP,CV,Gap,KN] = barrierQP(G,q,A,b,x0,s0,mu,epsgap)
%% 对数障碍内点法：min 1/2 x'Gx+q'x  s.t. Ax<=b
[m,~] = size(A);
x = x0(:);  s = s0;
CP = [];  CV = [];  Gap = [];  KN = [];
while m*s > epsgap
    % 内层：用牛顿法极小化障碍函数 phi_s(x) = f(x) + s*sum(-log(b-Ax))
    g  = G*x+q + s*A'*(1./(b-A*x));
    Hs = G + s*A'*diag(1./(b-A*x).^2)*A;
    k  = 0;
    while k < 200
        p = -Hs\g;
        % 牛顿减量判据：-g'p/2 已小于机器精度量级时，内层已收敛
        if -g'*p/2 < 1e-12*(1+abs(0.5*x'*G*x+q'*x)), break; end
        phi0 = 0.5*x'*G*x+q'*x - s*sum(log(b-A*x));
        t = 1;
        while true
            xn = x + t*p;
            if all(b-A*xn > 0)
                phi1 = 0.5*xn'*G*xn+q'*xn - s*sum(log(b-A*xn));
                if phi1 <= phi0 + 0.01*t*(g'*p), break; end
            end
            t = 0.5*t;
            if t < 1e-14, break; end
        end
        if t < 1e-14, break; end
        x = x + t*p;
        g  = G*x+q + s*A'*(1./(b-A*x));
        Hs = G + s*A'*diag(1./(b-A*x).^2)*A;
        k = k+1;
    end
    CP(:,end+1) = x;  CV(end+1) = 0.5*x'*G*x+q'*x;
    Gap(end+1) = m*s;  KN(end+1) = k;
    s = s/mu;
end
end

%% ==================== 实验2、3：SVM ====================

function [lam,w,b,info] = svm_separable(X,y)
%% 线性可分 SVM（算法47：主-对偶内点法）
%%   对偶问题  min 1/2 lam'*G*lam - sum(lam)
%%             s.t.  y'*lam = 0,  lam >= 0,   G = (y*y').*(X'*X)
%% 用对数障碍函数 phi_s(lam) = 1/2 lam'G lam - sum(lam) - s*sum(log(lam))
%% 沿中心路径 s -> 0 求解：每个 s 用“阻尼牛顿法 + 分数步到边界”求极小，
%% 等式约束 y'*lam = 0 用舒尔补消去，因此每个迭代点都严格可行。
N = size(X,2);
G = (y*y').*(X'*X);
lam = ones(N,1);                 % 严格可行初始点：y'*lam = sum(y) = 0 且 lam > 0
s = 1;  mu = 2;  nu = 0;         % 障碍参数从 1 开始按 s <- s/mu 递减
outer = 0;  nNewton = 0;
% G 的秩不超过样本维数（这里只有 2），s -> 0 时 H = G+s*diag(1./lam.^2) 条件数极大，
% 求解 H\y 会触发“矩阵接近奇异”提示；但右端项始终落在 H 的值域内，解是准确的，
% 这里局部静默该提示，函数返回时自动恢复（不改变任何数值结果）。
wsState = warning('off','MATLAB:nearlySingularMatrix');
cleanupObj = onCleanup(@() warning(wsState));    %#ok<NASGU>
while N*s > 1e-7 && outer < 120
    outer = outer+1;
    for it = 1:200
        g  = G*lam - 1 - s./lam;                 % 障碍函数梯度
        H  = G + s*diag(1./lam.^2);              % 障碍函数海森阵（对称正定）
        r1 = g + nu*y;
        r2 = y'*lam;
        % 舒尔补消去等式约束：解 [H y; y' 0][dlam;dnu] = -[r1;r2]
        a    = H\y;
        c    = H\r1;
        dnu  = (r2 - y'*c)/(y'*a);
        dlam = -c - dnu*a;                       % 构造上满足 y'dlam = -y'lam
        if any(~isfinite(dlam)), break; end       % 数值保护：避免病态矩阵污染后续迭代
        dec  = 0.5*(dlam'*H*dlam);                % 牛顿减量
        if dec < 1e-14*(1+abs(barrier1(lam,G,s))), break; end
        t = 1;
        m = dlam < 0;
        if any(m), t = min(1,0.99*min(-lam(m)./dlam(m))); end   % 分数步到边界
        p0 = barrier1(lam,G,s);
        while t > 1e-16                                 % Armijo 回溯
            l1 = lam + t*dlam;
            if all(l1 > 1e-16) && barrier1(l1,G,s) <= p0 - 0.25*t*dec, break; end
            t = 0.5*t;
        end
        if t <= 1e-16, break; end
        lam = l1;  nu = nu + t*dnu;  nNewton = nNewton + 1;
    end
    s = s/mu;
end
S = find(lam > 1e-5*max(lam));       % 相对阈值：lam_i 远大于 0 的才是支持向量
w = X*(lam.*y);                      % 全部样本求和（非支持向量的 lam 已趋于 0）
b = mean(y(S) - (w'*X(:,S))');
info.nSV = numel(S);  info.outer = outer;  info.newton = nNewton;  info.s = s;
end

function [lam,w,b,info] = svm_nonseparable(X,y,c)
%% 线性不可分 SVM（算法48：软间隔，0 <= lambda <= c）
%%   对偶问题  min 1/2 lam'*G*lam - sum(lam)  s.t. y'*lam = 0, 0 <= lam <= c
%% 障碍函数 phi_s(lam) = 1/2 lam'G lam - sum(lam)
%%            - s*[sum(log(lam)) + sum(log(c-lam))]
%% 与可分情形同一套：舒尔补消去等式约束 + 分数步到边界 + Armijo 回溯。
N = size(X,2);
G = (y*y').*(X'*X);
lam = (c/2)*ones(N,1);           % 严格可行初始点（0 < lam < c 且 y'*lam = 0）
s = 1;  mu = 2;  nu = 0;
outer = 0;  nNewton = 0;
% 同可分情形：0<=lam<=c 的上界使 1./(c-lam).^2 在 lam->c 时急剧增大，
% H 的条件数可达 1e17 量级，触发“矩阵接近奇异”提示；解仍准确，局部静默。
wsState = warning('off','MATLAB:nearlySingularMatrix');
cleanupObj = onCleanup(@() warning(wsState));    %#ok<NASGU>
while N*s > 1e-7 && outer < 120
    outer = outer+1;
    for it = 1:200
        g  = G*lam - 1 - s*(1./lam - 1./(c-lam));
        H  = G + s*diag(1./lam.^2 + 1./(c-lam).^2);
        r1 = g + nu*y;
        r2 = y'*lam;
        a    = H\y;
        cc   = H\r1;
        dnu  = (r2 - y'*cc)/(y'*a);
        dlam = -cc - dnu*a;
        if any(~isfinite(dlam)), break; end       % 数值保护
        dec  = 0.5*(dlam'*H*dlam);
        if dec < 1e-14*(1+abs(barrier2(lam,G,s,c))), break; end
        t = 1;
        m = dlam < 0;  p = dlam > 0;
        if any(m), t = min(t,0.99*min(-lam(m)./dlam(m))); end      % 下边界 lam>0
        if any(p), t = min(t,0.99*min((c-lam(p))./dlam(p))); end   % 上边界 lam<c
        p0 = barrier2(lam,G,s,c);
        while t > 1e-16
            l1 = lam + t*dlam;
            if all(l1 > 1e-16) && all(l1 < c-1e-16) && ...
               barrier2(l1,G,s,c) <= p0 - 0.25*t*dec, break; end
            t = 0.5*t;
        end
        if t <= 1e-16, break; end
        lam = l1;  nu = nu + t*dnu;  nNewton = nNewton + 1;
    end
    s = s/mu;
end
S  = find(lam > 1e-5*c);                        % 支持向量（含边界支持向量）
BS = find(lam > 1e-5*c & lam < c*(1-1e-5));      % 落在 0<lam<c 上的边界支持向量
w  = X*(lam.*y);
if ~isempty(BS)
    b = mean(y(BS) - (w'*X(:,BS))');
else
    b = 0;
end
info.nSV = numel(S);  info.nBSV = numel(BS);  info.outer = outer;  info.newton = nNewton;
end

function plotSVM(X,y,w,b,S)
%% 三维视角绘制 SVM：z 轴为决策函数值 w'x+b
%%   z=0 为分离超平面，z=+1 / z=-1 为两个间隔面，支持向量恰好贴在这两个面上
ax = gca;  hold(ax,'on');
C  = fig_pal();
fz = @(x1,x2) w(1)*x1 + w(2)*x2 + b;
z  = fz(X(1,:),X(2,:));

xl = [min(X(1,:))-0.7, max(X(1,:))+0.7];
yl = [min(X(2,:))-0.7, max(X(2,:))+0.7];
[Px,Py] = meshgrid(xl,yl);
Pz = fz(Px,Py);

% 三个平面：分离超平面与两个间隔面
surf(ax,Px,Py,Pz,'FaceColor',[0.15 0.15 0.15],'FaceAlpha',0.10, ...
     'EdgeColor','none','DisplayName','分离超平面 z=0');
surf(ax,Px,Py, ones(size(Pz)),'FaceColor',[0.20 0.55 0.90],'FaceAlpha',0.08, ...
     'EdgeColor','none','DisplayName','间隔面 z=+1');
surf(ax,Px,Py,-ones(size(Pz)),'FaceColor',[0.85 0.30 0.30],'FaceAlpha',0.08, ...
     'EdgeColor','none','HandleVisibility','off');

% 样本在 z=0 平面上的投影（虚影，用于看清平面位置）
scatter3(ax,X(1,:),X(2,:),zeros(size(z)),14,'MarkerFaceColor',[0.72 0.72 0.72], ...
         'MarkerEdgeColor','none','HandleVisibility','off');

% 两类样本与支持向量
g1 = y>0;  g2 = y<0;
scatter3(ax,X(1,g1),X(2,g1),z(g1),60,'o','MarkerFaceColor',C(1,:), ...
         'MarkerEdgeColor','w','LineWidth',0.8,'DisplayName','正类 y=+1');
scatter3(ax,X(1,g2),X(2,g2),z(g2),60,'s','MarkerFaceColor',C(4,:), ...
         'MarkerEdgeColor','w','LineWidth',0.8,'DisplayName','负类 y=-1');
scatter3(ax,X(1,S),X(2,S),z(S),180,'o','MarkerEdgeColor',[0.08 0.08 0.08], ...
         'LineWidth',1.6,'DisplayName','支持向量');

xlabel('x_1');  ylabel('x_2');  zlabel('w^T x + b');
view(ax,[-34 20]);  grid(ax,'on');  box(ax,'off');
legend(ax,'Location','northeast','Box','off','FontSize',9);
end

%% ==================== 实验4：不可行初始点牛顿法 ====================

function [x,nu,f,Rn,K] = infeasibleNewton(A,b)
%% 初始点不可行的等式约束牛顿法（算法44）：min -sum(log x) s.t. Ax=b
[m,n] = size(A);
x = ones(n,1);  nu = zeros(m,1);
alpha = 0.01;  beta = 0.5;  ep = 1e-14;
r = [-1./x+A'*nu; A*x-b];
Rn = r'*r;  K = 0;
while Rn(end) > ep && K < 500
    Hs = diag(1./(x.*x));
    Kk = [Hs, A'; A, zeros(m,m)];
    dy = -Kk\r;
    dx = dy(1:n);  dnu = dy(n+1:end);
    t = 1;
    while true
        x1 = x+t*dx;  nu1 = nu+t*dnu;
        if all(x1 > 0)
            r1 = [-1./x1+A'*nu1; A*x1-b];
            if r1'*r1 <= (1-alpha*t)^2*Rn(end), break; end
        end
        t = beta*t;
        if t < 1e-16, break; end
    end
    if t < 1e-16, break; end
    x = x1;  nu = nu1;  r = r1;
    Rn(end+1) = r'*r;  K = K+1;
end
f = -sum(log(x));
end

%% ==================== 障碍函数（供内点法线搜索使用） ====================

function v = barrier1(lam,G,s)
%% 可分 SVM 的对数障碍函数：1/2 lam'G lam - sum(lam) - s*sum(log lam)
v = 0.5*(lam'*G*lam) - sum(lam) - s*sum(log(lam));
end

function v = barrier2(lam,G,s,c)
%% 软间隔 SVM 的双侧障碍函数：再减去 s*sum(log(c-lam))
v = 0.5*(lam'*G*lam) - sum(lam) - s*(sum(log(lam)) + sum(log(c-lam)));
end
