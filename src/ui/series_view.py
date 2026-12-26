"""Shared numeric series plots for training results and evaluation."""
import numpy as np
import pyqtgraph as pg
from training.data.series import columns,errors,restore
from html import escape


def draw(grid,y,p,labels,dates,unit,zh,compact=False,total=None):
    grid.clear()
    y,p=[a.reshape(len(a),-1) for a in (y,p)]
    n,width=y.shape
    selected=[unit] if unit>=0 else range(min(width,4))
    scores=errors(y,p)
    for slot,j in enumerate(selected):
        plot=grid.addPlot(row=slot//2,col=slot%2)
        m=scores[j]
        name=escape(labels[j])
        size=f'{n}/{total}' if total and total>n else str(n)
        plot.setTitle(f'{name}   ·   MAE {m["mae"]:.3g}   ·   RMSE {m["rmse"]:.3g}   ·   n={size}',size='9pt')
        plot.showGrid(x=False,y=True,alpha=.16)
        if not compact or slot==0:
            plot.addLegend(offset=(6,4),labelTextSize='8pt',colCount=2)
        for a,color,label in [(y,'#215cc5','实际' if zh else 'Actual'),(p,'#008775','预测' if zh else 'Prediction')]:
            curve=plot.plot(a[:,j],pen=pg.mkPen(color,width=1.6),name=label,
                            symbol='o' if n<12 else None,symbolSize=5,symbolBrush=color)
            if n>3000:
                curve.setClipToView(True)
                curve.setDownsampling(auto=True,method='peak')
        if len(dates)==n:
            ticks=[(int(i),str(dates[i])) for i in np.unique(np.linspace(n//10,n-1-n//10,4,dtype=int))]
            plot.getAxis('bottom').setTicks([ticks])
        if not compact:
            plot.setLabel('bottom',('预测起点' if zh else 'Forecast origin') if len(dates)==n else ('样本序号' if zh else 'Sample index'))


def attach(widget,folder,data,task):
    import json
    from i18n.translate import T
    zh=T('训练完成')=='训练完成'
    y,p=data['target'],data['prediction']
    meta=json.loads((folder/'data_meta.json').read_text(encoding='utf8')) if (folder/'data_meta.json').exists() else {}
    spec=meta.get('series')
    names=columns(y.shape[1:],spec)
    dates=data['origins'] if 'origins' in data else []
    counts=meta.get('split',{}).get('counts') or [0,0,len(y)]
    y,p=restore(y,spec),restore(p,spec)
    title=('时间序列预测' if task=='forecasting' else '多输出回归') if zh else task.replace('_',' ').title()
    widget._add_item(title,lambda unit:draw(widget._glw,y,p,names,dates,unit,zh,total=counts[-1]),names if len(names)>1 else None)


def evaluate(w,report,fill):
    from PySide6.QtWidgets import QHeaderView
    zh=w.studio.zh
    spec=report.get('series')
    y,p=[restore(report[key],spec) for key in ('y_true','y_pred')]
    names=columns(y.shape[1:],spec)
    dates=report.get('origins',[])
    stats=errors(y,p)
    sel=w.series_select
    old=sel.currentIndex() if sel.count()==len(names)+1 else 0
    sel.blockSignals(True)
    sel.clear()
    sel.addItem(('前 4 项' if zh else 'First 4') if len(names)>4 else ('全部' if zh else 'All'))
    sel.addItems(names)
    sel.setCurrentIndex(old if 0<=old<=len(names) else 0)
    sel.blockSignals(False)
    sel.setVisible(len(names)>1)
    w.series_plot.show()
    w.inference_confusion_view.hide()
    draw(w.series_plot,y,p,names,dates,sel.currentIndex()-1,zh,True)
    y,p=[v.reshape(len(y),-1) for v in (y,p)]
    ids=[sel.currentIndex()-1] if sel.currentIndex()>0 else list(range(min(4,len(names))))
    shown=min(500,len(y))
    head=[('预测起点' if zh else 'Origin') if len(dates) else '#']
    for j in ids:
        head.extend([names[j]+suffix for suffix in ((' 实际',' 预测') if zh else (' actual',' prediction'))])
    rows=[[dates[i] if len(dates) else i]+[f'{v[i,j]:.5g}' for j in ids for v in (y,p)] for i in range(shown)]
    fill(w.inference_eval_table,head,rows)
    w.inference_eval_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    label=w.inference_eval_label
    vals=[]
    for j in ids:
        score=stats[j]['r2']
        vals.append(names[j]+'  R² '+(f'{score:.3f}' if score is not None else '—'))
    label.setWordWrap(True)
    split={'train':'训练集','val':'验证集','test':'测试集'}[report['split']] if zh else report['split'].title()
    label.setText(f"{split}   ·   {shown}/{len(y)} "+('行' if zh else 'rows')+'   ·   '+'    '.join(vals))
