"""Read-only view over the same measurements that go into metrics.json."""
from PySide6.QtWidgets import QDialog,QVBoxLayout,QTableWidget,QTableWidgetItem,QLabel,QHeaderView
from PySide6.QtCore import Qt
import pyqtgraph as pg


def show(window):
    s=getattr(window.training_charts,'_series',{})
    epochs=sorted(s.get('batch_ms',{}))
    zh=window.studio.zh
    d=QDialog(window)
    d.setWindowTitle('训练性能' if zh else 'Training performance')
    d.resize(990,540)
    layout=QVBoxLayout(d)
    if not epochs:
        layout.addWidget(QLabel('完成一轮训练后显示计时。' if zh else 'Timing appears after the first complete epoch.'))
        d.resize(380,100)
        d.exec()
        return
    plot=pg.PlotWidget(background='w')
    plot.setLabel('left','ms')
    plot.setLabel('bottom','Epoch')
    plot.showGrid(x=True,y=True,alpha=.16)
    plot.addLegend()
    for key,name,color in [('batch_ms','Batch P50','#215cc5'),('batch_p95_ms','Batch P95','#c97916'),('optimizer_ms','Optimizer','#05876c')]:
        plot.plot(epochs,[s[key][e] for e in epochs],pen=pg.mkPen(color,width=2),name=name,symbol='o',symbolSize=5,symbolBrush=color)
    layout.addWidget(plot,2)
    fields=['samples_s','load_ms','forward_ms','loss_ms','backward_ms','optimizer_ms','validation_s','exp_avg_subnormal']
    table=QTableWidget(len(epochs),len(fields))
    table.setHorizontalHeaderLabels(['样本/秒','读取 ms','前向 ms','损失 ms','反向 ms','更新 ms','验证 s','次正规数'] if zh else
        ['Samples/s','Load ms','Forward ms','Loss ms','Backward ms','Update ms','Val s','Subnormals'])
    table.setVerticalHeaderLabels([str(e) for e in epochs])
    table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    table.setEditTriggers(QTableWidget.NoEditTriggers)
    for i,e in enumerate(epochs):
        for j,k in enumerate(fields):
            item=QTableWidgetItem(format(s[k][e],'.0f' if j in (0,7) else '.3f'))
            item.setTextAlignment(Qt.AlignCenter)
            table.setItem(i,j,item)
    table.scrollToBottom()
    layout.addWidget(table,1)
    layout.addWidget(QLabel('阶段耗时为中位数，反向包含梯度监测。次正规数取自 Adam 一阶矩。' if zh else
        'Stage medians exclude first and last batches for long runs. Backward includes gradient monitoring. Subnormals count Adam first moments.'))
    d.exec()
