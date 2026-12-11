function fig_save(h,fp)
%FIG_SAVE  以 200 dpi 保存图片（优先 exportgraphics，失败则回退 print）
if exist('exportgraphics','file') == 2
    try
        exportgraphics(h,fp,'Resolution',200);
        return;
    catch
        % 老版本或不支持的图形对象，走 print 兜底
    end
end
set(h,'PaperPositionMode','auto');
print(h,fp,'-dpng','-r200');
end
