"""训练与结果页签的"训练过程"视图：四组动态图（pyqtgraph）。



图 1（左上）：train / val loss 曲线（按 epoch，训练结束后标出最佳轮次）
图 2（右上）：当前 epoch 的批内曲线——batch loss（左轴，浅色原始值 + 深色平滑值，
              灰色为上一轮平滑曲线）与梯度 L2 范数（右轴，灰色为上一轮）双纵轴
图 3（左下）：验证集各类别召回率 / 准确率分组柱状图（百分数）+ 整体准确率水平线
图 4（右下）：验证集整体准确率 / 平均（宏）召回率曲线（百分数，纵轴自适应）；
              回归任务改为验证 MAE / R²



四幅图按 2×2 均分（上下各占一半高度）。
接口（均在主线程调用）：
    reset()                 开始新一次训练前清空
    update_batch(d)         批内进度（节流后）；d 含 epoch/batch/n_batches/loss/grad_norm
    update_epoch(epoch, m)  每轮刷新；m 即 trainer 的进度字典
    finish(summary)         训练结束：标出最佳轮次、附测试集结果
    show_run(run_dir)       读取 run 目录的 metrics.json / confusion.json 回放
未安装 pyqtgraph 时 create_training_charts() 返回一个提示标签，不影响其余功能。

命名约定（12-04）：图中"准确率"= precision（各类别），"整体准确率/acc"= accuracy。
"""
import json
import math
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from i18n.translate import T
from training.history import load_run_history

try:
    import pyqtgraph as pg
except ImportError:  # 未安装时降级
    pg = None


TRAIN_COLOR = "#2F6FB5"
VAL_COLOR = "#E07B00"
GOOD_COLOR = "#2E8B57"
GRAD_COLOR = "#7B4FA3"
GHOST_COLOR = "#B0B7C3"
MAX_TICK_LABELS = 20           # 坐标轴最多显示的类别标签数
EMA_ALPHA = 0.3                # 批内 loss 平滑系数（越大越贴近原始值）
PERCENT_LABEL = "百分比 (%)"


def per_class_recall_precision(matrix):
    """由混淆矩阵（行=真实，列=预测）计算每类召回率、准确率(precision)与整体准确率(acc)。"""
    m = np.asarray(matrix, dtype=float)
    diag = np.diag(m)
    row_sum = m.sum(axis=1)
    col_sum = m.sum(axis=0)
    recall = np.divide(diag, row_sum, out=np.zeros_like(diag), where=row_sum > 0)
    precision = np.divide(diag, col_sum, out=np.zeros_like(diag), where=col_sum > 0)
    total = m.sum()
    accuracy = float(diag.sum() / total) if total > 0 else 0.0
    return recall, precision, accuracy


def macro_recall(matrix):
    """各类别召回率的平均值（不含验证集中没有样本的类别）。"""
    recall, _, _ = per_class_recall_precision(matrix)
    present = np.asarray(matrix, dtype=float).sum(axis=1) > 0
    return float(recall[present].mean()) if present.any() else 0.0


def class_ticks(n, class_names):
    names = list(class_names) if class_names else [str(i) for i in range(n)]
    step = max(1, int(np.ceil(n / MAX_TICK_LABELS)))
    return [[(i + 0.5, names[i]) for i in range(0, n, step)]]


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


class TrainingCharts(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=False, background="w", foreground="k")
        self._glw = pg.GraphicsLayoutWidget()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._glw)

        # 2×2 四幅图，上下对半分
        self._glw.ci.layout.setRowStretchFactor(0, 1)
        self._glw.ci.layout.setRowStretchFactor(1, 1)
        self.p_loss = self._glw.addPlot(row=0, col=0)
        self.p_batch = self._glw.addPlot(row=0, col=1)
        self.p_pr = self._glw.addPlot(row=1, col=0)
        self.p_acc = self._glw.addPlot(row=1, col=1)

        # 批内图的双纵轴：左轴 batch loss，右轴梯度 L2 范数（独立 ViewBox）
        self._grad_vb = pg.ViewBox()
        self.p_batch.showAxis("right")
        self.p_batch.scene().addItem(self._grad_vb)
        self.p_batch.getAxis("right").linkToView(self._grad_vb)
        self._grad_vb.setXLink(self.p_batch)
        self._grad_vb.sigResized.connect(self._sync_grad_view)
        self.p_batch.vb.sigResized.connect(self._sync_grad_view)

        for plot in (self.p_loss, self.p_batch, self.p_pr, self.p_acc):
            for axis in ("left", "bottom"):
                plot.getAxis(axis).enableAutoSIPrefix(False)   # 不用 ×0.001 之类的缩放
        for plot in (self.p_loss, self.p_batch, self.p_acc):
            plot.showGrid(x=True, y=True, alpha=0.25)
        self.p_loss.addLegend(offset=(-10, 10))      # 右上角
        self._batch_legend = self.p_batch.addLegend(offset=(10, 10))
        self.p_acc.addLegend(offset=(-10, -10))      # 右下角
        self.p_loss.setLabel("bottom", "epoch")
        self.p_acc.setLabel("bottom", "epoch")
        self.p_batch.setLabel("left", "batch loss")
        self.p_batch.setLabel("right", "‖g‖₂")
        self.p_batch.setLabel("bottom", "batch")

        self.reset()

    def _sync_grad_view(self):
        """右轴 ViewBox 的几何始终与主图对齐（pyqtgraph 双轴的标准做法）。"""
        self._grad_vb.setGeometry(self.p_batch.vb.sceneBoundingRect())

    def retranslate(self):
        """切换语言时：还没有任何数据的空闲图表直接重置，让标题和图例换成当前语言。"""
        if not self._epochs and not self._bx:
            self.reset()

    # ---------- 对外接口 ----------
    def reset(self):
        self._epochs = []
        self._series = {}
        self._display_curves={}
        self._marked_epoch=None
        self._mode = None            # "cls" / "reg"
        self._best_line = None
        self._last_conf = None
        self._numeric_panel=False
        self.p_pr.setLabel("bottom","")
        self.p_pr.setLabel("left","")
        self._batch_epoch = None
        self._bx, self._bloss, self._bema, self._bgn = [], [], [], []
        self._ema = None
        for plot in (self.p_loss, self.p_batch, self.p_pr, self.p_acc):
            plot.clear()
        self._grad_vb.clear()        # 双轴 ViewBox 里的梯度曲线单独清
        self._batch_legend.clear()   # 手动加入的梯度图例项也要清掉，否则会重复残留
        self.p_pr.getAxis("bottom").setTicks(None)
        self.p_acc.enableAutoRange(axis=pg.ViewBox.YAxis, enable=True)
        self._grad_vb.enableAutoRange(axis=pg.ViewBox.YAxis, enable=True)

        self.p_loss.setTitle(T("损失曲线（train / val）"))
        self.p_batch.setTitle(T("批内损失（等待训练…）"))
        self.p_pr.setTitle(T("验证集各类别召回率（蓝）/ 准确率（橙）"))
        self.p_acc.setTitle(T("验证集 整体准确率 / 平均召回率"))
        self.p_loss.setLabel("left", "loss")

        self._curve_train_loss = self._make_curve(
            self.p_loss, "train loss", TRAIN_COLOR)
        self._curve_val_loss = self._make_curve(
            self.p_loss, "val loss", VAL_COLOR)

        self._ghost_loss = self.p_batch.plot(
            [], [], name=T("上一轮（平滑）"), pen=pg.mkPen(GHOST_COLOR, width=2))
        self._curve_raw = self.p_batch.plot(
            [], [], name="batch loss", pen=pg.mkPen((47, 111, 181, 110), width=1))
        self._curve_ema = self.p_batch.plot(
            [], [], name=T("平滑"), pen=pg.mkPen(TRAIN_COLOR, width=2.5))
        # 梯度曲线画在右轴 ViewBox；手动加进图例（plot() 不会自动登记）
        self._ghost_grad = pg.PlotDataItem(
            [], [], pen=pg.mkPen(GHOST_COLOR, width=2))
        self._curve_grad = pg.PlotDataItem(
            [], [], name=T("梯度范数"), pen=pg.mkPen(GRAD_COLOR, width=2))
        self._grad_vb.addItem(self._ghost_grad)
        self._grad_vb.addItem(self._curve_grad)
        self._batch_legend.addItem(self._ghost_grad, T("上一轮（梯度）"))
        self._batch_legend.addItem(self._curve_grad, T("梯度范数（右轴）"))

        self._curve_a = None
        self._curve_b = None
        self._placeholder(self.p_pr, T("等待训练…"))

    def update_batch(self, data):
        """批内进度：data 含 epoch、batch、n_batches、loss、grad_norm。"""
        epoch = data.get("epoch")
        n_batches = max(int(data.get("n_batches") or 1), 1)
        if epoch != self._batch_epoch:
            self._roll_epoch(epoch, n_batches)

        points=data.get("points") or [(data.get("batch",len(self._bx)+1),data.get("loss"),data.get("grad_norm"))]
        for batch,loss,grad in points:
            self._bx.append(batch)
            self._bloss.append(loss if _finite(loss) else float("nan"))
            self._bgn.append(grad if _finite(grad) else float("nan"))
            if _finite(loss):
                self._ema = (loss if self._ema is None
                             else EMA_ALPHA * loss + (1 - EMA_ALPHA) * self._ema)
            self._bema.append(self._ema if self._ema is not None else float("nan"))

        if len(self._bx)>360:
            # Compact visible history only, keeping endpoints and local extrema.
            from math import isfinite
            keep={0,len(self._bx)-1}
            for start in range(1,len(self._bx)-1,12):
                end=min(start+12,len(self._bx)-1)
                for values in (self._bloss,self._bgn,self._bema):
                    valid=[k for k in range(start,end) if isfinite(values[k])]
                    if valid:
                        keep.update((min(valid,key=values.__getitem__),max(valid,key=values.__getitem__)))
            order=sorted(keep)
            for values in (self._bx,self._bloss,self._bgn,self._bema):
                values[:]=[values[k] for k in order]
        if len(self._bx)-len(points)<=1:
            for curve in (self._curve_raw,self._curve_grad,self._curve_ema):
                curve.setSymbol("o" if len(self._bx)==1 else None)
                curve.setSymbolSize(6)
        self._curve_raw.setData(self._bx, self._bloss)
        self._curve_ema.setData(self._bx, self._bema)
        self._curve_grad.setData(self._bx, self._bgn)
        if len(self._bx)>1 and self._bx[-1]!=n_batches and len(self._bx)%5:return
        self.p_batch.setTitle(
            T("批内损失：第 {} 轮，batch {}/{}（左轴 loss / 右轴 ‖g‖₂）",
              epoch, self._bx[-1], n_batches))

    def update_epoch(self, epoch, metrics):
        metrics = dict(metrics)
        confusion = metrics.get("val_confusion")
        if confusion is not None:
            metrics["val_recall"] = macro_recall(confusion)

        self._epochs.append(epoch)
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self._series.setdefault(key, {})[epoch] = float(value)

        self._set_curve(self._curve_train_loss, "train_loss")
        self._set_curve(self._curve_val_loss, "val_loss")

        if self._mode is None:
            self._setup_metric_plot(metrics)
        if self._mode=="structured":
            self._set_curve(self._curve_a,self._keys[0])
            self._set_curve(self._curve_b,self._keys[1])
        elif self._mode == "cls":
            self._set_curve(self._curve_a, "val_acc", scale=100.0)
            self._set_curve(self._curve_b, "val_recall", scale=100.0)
        elif self._mode == "reg":
            self._set_curve(self._curve_a, "val_mae")
            self._set_curve(self._curve_b, "val_r2")

        if confusion is not None:
            names = metrics.get("class_names")
            self._last_conf = (epoch, confusion, names)
            self._draw_recall_precision(epoch, confusion, names)
        elif "val_mae" in metrics:
            values=[metrics[k] for k in metrics if k.startswith("val_output_")]
            ticks=[f"Y{i+1}" for i in range(len(values))]
            title="Validation MAE by output" if T("训练完成")!="训练完成" else "各输出验证 MAE"
            if not values:
                values=[metrics["val_mae"],math.sqrt(max(0,metrics.get("val_mse",metrics.get("val_loss",0))))]
                ticks=["MAE","RMSE"]
                title="Validation errors" if T("训练完成")!="训练完成" else "验证误差"
            plot=self.p_pr
            self._numeric_panel=True
            plot.clear()
            plot.setTitle(title+(" · 1–16" if len(values)==16 else ""))
            plot.getAxis("bottom").setTicks([list(enumerate(ticks))])
            plot.setLabel("left","Error" if T("训练完成")!="训练完成" else "误差")
            plot.addItem(pg.BarGraphItem(x=np.arange(len(values)),height=values,width=.56,brush=TRAIN_COLOR))
            plot.setXRange(-.65,len(values)-.35,padding=0)
            plot.setYRange(0,max(max(values),1e-8)*1.12,padding=0)
        elif self._last_conf is None:
            note = (T("回归任务无类别指标") if self._mode == "reg"
                    else T("无类别指标数据（无验证集或类别数过多）"))
            self._placeholder(self.p_pr, note)

    def finish(self, summary):
        best_epoch = summary.get("best_epoch")
        if best_epoch:
            if self._best_line is not None:
                self.p_loss.removeItem(self._best_line)
            self._best_line = pg.InfiniteLine(
                pos=self._x(best_epoch), angle=90,
                pen=pg.mkPen(GOOD_COLOR, width=1.5, style=Qt.PenStyle.DashLine),
                label=f"best {best_epoch}",
                labelOpts={"position": 0.9, "color": GOOD_COLOR})
            self._marked_epoch=best_epoch
            self.p_loss.addItem(self._best_line)
        if self._bx:
            self.p_batch.setTitle(
                T("批内损失：训练结束（最后一轮为第 {} 轮）", self._batch_epoch))
        test = summary.get("test") or {}
        if self._mode == "cls" and isinstance(test.get("acc"), (int, float)):
            text = T("测试集 acc={}%", f"{test['acc'] * 100:.2f}")
            if test.get("confusion") is not None:
                text += f" recall={macro_recall(test['confusion']) * 100:.2f}%"
            self.p_acc.setTitle(T("验证集 整体准确率 / 平均召回率") + "  " + text)
        elif self._mode == "reg":
            parts = [f"{k}={test[k]:.4f}" for k in ("mae", "r2")
                     if isinstance(test.get(k), (int, float))]
            if parts:
                self.p_acc.setTitle(T("验证 MAE / R²  测试集 {}", " ".join(parts)))

    def show_run(self, run_dir):
        """回放某次运行的逐轮记录；返回载入的轮数，没有可读记录时返回 0。"""
        try:
            history = load_run_history(run_dir)
        except Exception:
            return 0
        records = history["epochs"]
        if not records:
            return 0
        per_epoch = {c["epoch"]: c["matrix"] for c in history["confusion"]}
        names = history["class_names"]

        self.reset()
        self.p_batch.setTitle(T("批内损失（回放不含逐批数据）"))
        for record in records:
            payload = dict(record)
            epoch = payload.get("epoch", len(self._epochs) + 1)
            if epoch in per_epoch:
                payload["val_confusion"] = per_epoch[epoch]
                payload["class_names"] = names
            self.update_epoch(epoch, payload)
        self.finish({"best_epoch": history["best_epoch"],
                     "test": history["test"]})
        return len(records)

    # ---------- 内部绘制 ----------
    def _roll_epoch(self, epoch, n_batches):
        """进入新的 epoch：把上一轮曲线变灰作参照，清空当前轮缓冲。"""
        if self._bx:
            self._ghost_loss.setData(self._bx, self._bema)
            self._ghost_grad.setData(self._bx, self._bgn)
        self._ema=None
        self._batch_epoch = epoch
        self._bx, self._bloss, self._bema, self._bgn = [], [], [], []
        self.p_batch.setXRange(0, n_batches, padding=0.02)   # 右轴已 XLink，自动跟随

    @staticmethod
    def _make_curve(plot, name, color):
        return plot.plot([], [], name=name, pen=pg.mkPen(color, width=2),
                         symbol="o", symbolSize=6,
                         symbolBrush=color, symbolPen=color)

    def _x(self, epoch):
        key=getattr(self,'axis_key','epoch')
        if key=='epoch':return epoch
        return self._series.get(key,{}).get(epoch,float('nan'))

    def change_axis(self,index):
        self.axis_key=('epoch','global_step','samples_seen','elapsed_s')[index]
        for plot in (self.p_loss,self.p_acc):
            plot.setLabel('bottom',('epoch','step','samples','s')[index])
        for curve,(key,scale) in list(self._display_curves.items()):
            self._set_curve(curve,key,scale)
        if self._marked_epoch and self._best_line is not None:
            v=self._x(self._marked_epoch)
            self._best_line.setVisible(v==v)
            if v==v:self._best_line.setValue(v)

    def _set_curve(self, curve, key, scale=1.0):
        if curve is None:
            return
        data = self._series.get(key)
        if not data:
            return
        xs = sorted(data)
        self._display_curves[curve]=(key,scale)
        if getattr(self,'axis_key','epoch')!='epoch':
            xs=[x for x in xs if x in self._series.get(self.axis_key,{})]
        curve.setData([self._x(x) for x in xs], [data[x] * scale for x in xs])

    def _setup_metric_plot(self, metrics):
        if any(k in metrics for k in ("val_f1","val_miou","val_rmse")):
            self._mode="structured"
            self._keys=("val_f1","val_recall") if "val_f1" in metrics else (("val_acc","val_miou") if "val_miou" in metrics else ("val_mae","val_rmse"))
            self.p_acc.setTitle(" / ".join(self._keys))
            self._curve_a=self._make_curve(self.p_acc,self._keys[0],TRAIN_COLOR)
            self._curve_b=self._make_curve(self.p_acc,self._keys[1],VAL_COLOR)
        elif "val_acc" in metrics or "train_acc" in metrics:
            self._mode = "cls"
            self.p_acc.setTitle(T("验证集 整体准确率 / 平均召回率"))
            self.p_acc.setLabel("left", T(PERCENT_LABEL))
            self._curve_a = self._make_curve(self.p_acc, "val acc", VAL_COLOR)
            self._curve_b = self._make_curve(
                self.p_acc, "val recall", GOOD_COLOR)
        else:
            self._mode = "reg"
            self.p_acc.setTitle(T("验证 MAE / R²"))
            self.p_acc.setLabel("left", "value")
            self._curve_a = self._make_curve(self.p_acc, "val MAE", TRAIN_COLOR)
            self._curve_b = self._make_curve(self.p_acc, "val R²", VAL_COLOR)
        self.p_acc.enableAutoRange(axis=pg.ViewBox.YAxis, enable=True)

    @staticmethod
    def _placeholder(plot, text):
        plot.clear()
        item = pg.TextItem(text, color=(120, 120, 120), anchor=(0.5, 0.5))
        plot.addItem(item)
        item.setPos(0.5, 0.5)
        plot.setXRange(0, 1)
        plot.setYRange(0, 1)

    def _draw_recall_precision(self, epoch, matrix, class_names):
        plot = self.p_pr
        plot.clear()
        recall, precision, accuracy = per_class_recall_precision(matrix)
        n = len(recall)
        xs = np.arange(n) + 0.5
        plot.addItem(pg.BarGraphItem(x=xs - 0.2, height=recall * 100, width=0.38,
                                     brush=TRAIN_COLOR))
        plot.addItem(pg.BarGraphItem(x=xs + 0.2, height=precision * 100, width=0.38,
                                     brush=VAL_COLOR))
        plot.addItem(pg.InfiniteLine(
            pos=accuracy * 100, angle=0,
            pen=pg.mkPen(GOOD_COLOR, width=1.5, style=Qt.PenStyle.DashLine),
            label=T("整体 acc {}%", f"{accuracy * 100:.1f}"),
            labelOpts={"position": 0.95, "color": GOOD_COLOR}))
        plot.getAxis("bottom").setTicks(class_ticks(n, class_names))
        plot.setXRange(0, n, padding=0.02)
        plot.setYRange(0, 105, padding=0)
        plot.setLabel("bottom", T("类别"))
        plot.setLabel("left", T(PERCENT_LABEL))
        plot.setTitle(T("验证集各类别召回率（蓝）/ 准确率（橙）  第 {} 轮", epoch))


class _NoCharts(QLabel):
    """未安装 pyqtgraph 时的占位，接口与 TrainingCharts 一致但什么也不做。"""



    def __init__(self, parent=None):
        super().__init__(T("未安装 pyqtgraph，无法显示训练图表。") + "\n"
                         + T("请运行：")
                         + ".\\.venv312\\Scripts\\python.exe -m pip install pyqtgraph",
                         parent)

    def reset(self): pass
    def update_batch(self, data): pass
    def update_epoch(self, epoch, metrics): pass
    def finish(self, summary): pass
    def show_run(self, run_dir): return False


def create_training_charts(parent=None):
    return TrainingCharts(parent) if pg is not None else _NoCharts(parent)