function run_ch8()
%% ================================================================
%% 第8章  约束优化：二次规划的数值方法
%%   实验1  等式约束二次规划：零空间法（算法39）与直接求解KKT系统对比
%%   实验2  不等式约束二次规划：有效集法 + 穷举法验证
%% 运行方法：在 MATLAB 命令行输入  run_ch8
%% ================================================================
clc; close all;
here = fileparts(mfilename('fullpath'));
figdir = fullfile(here,'fig');
if ~exist(figdir,'dir'), mkdir(figdir); end
set(0,'DefaultAxesFontName','SimHei','DefaultTextFontName','SimHei', ...
      'DefaultAxesFontSize',10);
rng(8);

%% ================= 实验1：等式约束二次规划 =================
fprintf('========== 实验1：等式约束二次规划  min 1/2 x''Gx+q''x  s.t. Ax=b ==========\n');
n = 20;  m = 8;
B = randn(n,n);  G = B'*B + 0.1*eye(n);  G = (G+G')/2;   % 对称正定
q = randn(n,1);
A = randn(m,n);
xf = randn(n,1);  b = A*xf;                              % 构造相容的右端项

% (1) 零空间法
tic;  [x1,lam1,f1] = eqQP_nullspace(G,q,A,b);  t1 = toc;
r1 = norm(G*x1+q+A'*lam1);  s1 = norm(A*x1-b);

% (2) 直接求解 KKT 系统
tic;
K = [G, A'; A, zeros(m,m)];
sol = K\[-q; b];
t2 = toc;
x2 = sol(1:n);  lam2 = sol(n+1:end);  f2 = 0.5*x2'*G*x2+q'*x2;
r2 = norm(G*x2+q+A'*lam2);  s2 = norm(A*x2-b);

fprintf('零空间法  ：f=%.10f，||Gx+q+A''lam||=%.2e，||Ax-b||=%.2e，耗时 %.4f ms\n', ...
        f1,r1,s1,t1*1000);
fprintf('直接解KKT ：f=%.10f，||Gx+q+A''lam||=%.2e，||Ax-b||=%.2e，耗时 %.4f ms\n', ...
        f2,r2,s2,t2*1000);
fprintf('两法最优解之差 ||x1-x2|| = %.2e\n',norm(x1-x2));

% 零空间法的可行性：验证 Z 的列构成 A 的零空间
[Qn,~] = qr(A');  Z = Qn(:,m+1:n);
fprintf('零空间基的验证：||A*Z|| = %.2e（应为 0），Z 的列数 = %d = n-m\n', ...
        norm(A*Z),size(Z,2));

% ---------------- 图8-1：两种方法的残差对比（横向棒棒糖图） ----------------
C = fig_pal();
h1 = fig_style('ch8-实验1',880,500);
ax = axes(h1);  hold(ax,'on');
vals = max([r1 s1 r2 s2],1e-18);
labs = {'零空间法：KKT 平稳性残差','零空间法：约束违反度', ...
        '直接解 KKT：KKT 平稳性残差','直接解 KKT：约束违反度'};
col  = [C(1,:); C(1,:); C(4,:); C(4,:)];
for i = 1:4
    plot(ax,[min(vals)*0.4 vals(i)],[i i],'-','Color',[0.84 0.84 0.84], ...
         'LineWidth',1.6,'HandleVisibility','off');
    plot(ax,vals(i),i,'o','MarkerSize',9,'MarkerFaceColor',col(i,:), ...
         'MarkerEdgeColor','w','LineWidth',1.2);
    text(ax,vals(i)*1.7,i,sprintf('%.1e',vals(i)),'FontSize',10, ...
         'VerticalAlignment','middle','Color',[0.25 0.25 0.25]);
end
set(ax,'XScale','log','YTick',1:4,'YTickLabel',labs,'YLim',[0.4 4.6]);
xlim(ax,[min(vals)*0.35 max(vals)*20]);
xlabel('残差（对数刻度）');
title('图8-1  两种方法求解等式约束二次规划的精度对比');
grid(ax,'on');  box(ax,'off');
fig_save(h1,fullfile(figdir,'ch8_1_eqQP_residual.png'));

%% ================= 实验2：不等式约束二次规划（有效集法） =================
fprintf('\n========== 实验2：不等式约束二次规划  min 1/2 x''Gx+q''x  s.t. Ax<=b ==========\n');
G2 = 2*eye(2);  q2 = [-2;-5];
A2 = [-1  2;
       1  1;
       1 -2;
      -1  0;
       0 -1];
b2 = [2;6;2;0;0];
x0 = [0.5;0.5];
fprintf('约束：-x1+2x2<=2, x1+x2<=6, x1-2x2<=2, -x1<=0, -x2<=0\n');

[xa,Wa,Hist,Fa] = qp_activeset(G2,q2,A2,b2,x0);
fprintf('\n有效集法结果：x* = (%.6f, %.6f)，f* = %.6f，迭代 %d 步\n', ...
        xa(1),xa(2),0.5*xa'*G2*xa+q2'*xa,numel(Fa)-1);
act = find(Wa);
fprintf('起作用约束：');
for i = 1:numel(act)
    fprintf('#%d ',act(i));
end
fprintf('（共 %d 个）\n',numel(act));

% 穷举法验证（枚举所有可能的起作用约束组合）
[xb,fb] = qp_bruteforce(G2,q2,A2,b2);
fprintf('穷举法验证  ：x* = (%.6f, %.6f)，f* = %.6f\n',xb(1),xb(2),fb);
fprintf('两法之差 ||xa-xb|| = %.2e\n',norm(xa-xb));

% ---------------- 图8-2：三维目标函数曲面 + 可行域 + 迭代路径 ----------------
V = [];
for i = 1:size(A2,1)
    for j = i+1:size(A2,1)
        M = [A2(i,:);A2(j,:)];
        if abs(det(M)) > 1e-10
            p = M\[b2(i);b2(j)];
            if all(A2*p <= b2+1e-9), V = [V p]; end
        end
    end
end
Kk = convhull(V(1,:),V(2,:));

h2 = fig_style('ch8-实验2a',1040,720);
ax = axes(h2);  hold(ax,'on');
[Xg,Yg] = meshgrid(linspace(-0.2,3,140),linspace(-0.2,3,140));
Zg = 0.5*(G2(1,1)*Xg.^2+2*G2(1,2)*Xg.*Yg+G2(2,2)*Yg.^2) + q2(1)*Xg+q2(2)*Yg;
surf(ax,Xg,Yg,Zg,'EdgeColor','none','FaceAlpha',0.34);   % 半透明，路径可透出
shading interp;
colormap(ax,parula(256));

zb = 0.5*xa'*G2*xa+q2'*xa - 0.45;               % 可行域贴着最优点高度画，避免被曲面遮挡
patch(ax,V(1,Kk),V(2,Kk),zb*ones(1,numel(Kk)),[0.30 0.55 0.85], ...
      'FaceAlpha',0.30,'EdgeColor',[0.18 0.40 0.72],'LineWidth',1.6);

zf = 0.5*(G2(1,1)*Hist(1,:).^2 + 2*G2(1,2)*Hist(1,:).*Hist(2,:) ...
        + G2(2,2)*Hist(2,:).^2) + q2(1)*Hist(1,:) + q2(2)*Hist(2,:);
plot3(ax,Hist(1,:),Hist(2,:),zf+0.55,'-o','Color',[0.04 0.28 0.72], ...
      'MarkerSize',8,'MarkerFaceColor',[0.35 0.55 0.92],'MarkerEdgeColor','w','LineWidth',3.0);
fstar8 = 0.5*xa'*G2*xa+q2'*xa;
plot3(ax,xa(1),xa(2),fstar8+0.55,'p','MarkerSize',22, ...
      'MarkerFaceColor',[0.98 0.80 0.15],'MarkerEdgeColor','k','LineWidth',1.2);
text(ax,Hist(1,1),Hist(2,1),zf(1)+1.0,'x_0','FontSize',12);

xlabel('x_1');  ylabel('x_2');  zlabel('f(x)');
view(ax,[-32 50]);  grid(ax,'on');  box(ax,'off');
title('图8-2  有效集法的迭代路径与可行域（曲面为 f(x)）');
legend({'f(x) 曲面','可行域','迭代路径','最优点'},'Location','northeast','Box','off');
fig_save(h2,fullfile(figdir,'ch8_2_activeset_path.png'));

% ---------------- 图8-3：目标函数值的收敛过程 ----------------
h3 = fig_style('ch8-实验3',860,540);
ax = axes(h3);  hold(ax,'on');
ks = 0:numel(Fa)-1;
plot(ax,ks,Fa,'-o','Color',C(1,:),'MarkerSize',10,'MarkerFaceColor',C(1,:), ...
     'MarkerEdgeColor','w','LineWidth',2.2);
dy = 0.07*(max(Fa)-min(Fa));
for i = 1:numel(Fa)
    text(ax,ks(i),Fa(i)+dy,sprintf('%.4f',Fa(i)),'HorizontalAlignment','center', ...
         'FontSize',10,'Color',[0.25 0.25 0.25]);
end
xlim(ax,[-0.35 numel(Fa)-0.65]);
ylim(ax,[min(Fa)-4*dy max(Fa)+4*dy]);
xlabel('迭代次数 k');  ylabel('f(x_k)');
title(sprintf('图8-3  有效集法目标函数值的收敛（%d 步达到最优）',numel(Fa)-1));
grid(ax,'on');  box(ax,'off');
fig_save(h3,fullfile(figdir,'ch8_3_activeset_conv.png'));

fprintf('\n第8章仿真结束，图片已保存到：%s\n',figdir);
end

%% ==================== 局部函数 ====================

function [x,lam,f] = eqQP_nullspace(G,q,A,b)
%% 零空间法求解等式约束二次规划（教材 8.1.2 节 算法39）
[m,n] = size(A);
[Q,R] = qr(A');
Y = Q(:,1:m);  Z = Q(:,m+1:n);
wY = (A*Y)\b;
wZ = -(Z'*G*Z)\(Z'*G*Y*wY+Z'*q);
x  = Y*wY + Z*wZ;
lam = (A*Y)'\(-Y'*G*x-Y'*q);
f  = 0.5*x'*G*x + q'*x;
end

function [x,W,Hist,F] = qp_activeset(G,q,A,b,x0)
%% 原始有效集法求解凸二次规划 min 1/2 x'Gx+q'x  s.t. Ax<=b
x = x0(:);  m = size(A,1);
W = false(m,1);                 % 起作用约束集合
Hist = x;  F = 0.5*x'*G*x+q'*x;
for it = 1:100
    Aw = A(W,:);  nW = sum(W);
    gk = G*x + q;
    % 求解等式约束子问题，得到搜索方向 p
    if nW == 0
        p = -G\gk;  mu = [];
    else
        K = [G, Aw'; Aw, zeros(nW,nW)];
        sol = K\[-gk; zeros(nW,1)];
        p = sol(1:numel(x));  mu = sol(numel(x)+1:end);
    end
    if norm(p) < 1e-9                       % 当前点已是子问题最优解
        if nW == 0
            lam = [];
        else
            lam = -(Aw*Aw')\(Aw*gk);        % 计算拉格朗日乘子
        end
        if isempty(lam) || all(lam >= -1e-9)
            break;                          % 所有乘子非负，得到最优解
        else
            [~,idx] = min(lam);             % 去掉乘子最负的约束
            ii = find(W);  W(ii(idx)) = false;
        end
    else
        alpha = 1;  block = 0;
        for i = 1:m
            if ~W(i) && A(i,:)*p > 1e-12
                a = (b(i)-A(i,:)*x)/(A(i,:)*p);
                if a < alpha, alpha = a; block = i; end
            end
        end
        x = x + alpha*p;
        if alpha < 1, W(block) = true; end  % 遇到新的阻挡约束
    end
    Hist(:,end+1) = x;
    F(end+1) = 0.5*x'*G*x+q'*x;
end
end

function [xbest,fbest] = qp_bruteforce(G,q,A,b)
%% 穷举法：枚举所有可能的起作用约束组合，验证有效集法的结果
n = size(A,1);  xbest = [];  fbest = inf;
for mask = 0:(2^n-1)
    S = find(bitget(mask,1:n));
    if numel(S) > size(A,2), continue; end
    if isempty(S)
        x = -G\q;
    else
        AS = A(S,:);  bS = b(S);
        if rank(AS) < numel(S), continue; end
        [x,~,~] = eqQP_nullspace(G,q,AS,bS);
    end
    if all(A*x <= b+1e-8)                   % 可行性检验
        if ~isempty(S)
            lam = -(A(S,:)*A(S,:)')\A(S,:)*(G*x+q);
            if any(lam < -1e-8), continue; end   % 乘子非负检验
        end
        f = 0.5*x'*G*x+q'*x;
        if f < fbest, fbest = f; xbest = x; end
    end
end
end
