"""训练与结果页签的"训练结果"视图：训练结束后用大图查看测试集结果与模型权重。


第一个下拉菜单选择要看的图：
    · 测试集混淆矩阵（颜色=按行归一化，数字=样本数）
    · 测试集各类别召回率 / 准确率（百分数）
    · 测试集推理结果热力图（按真实类别平均的预测概率）
    · 类别显著图（全部或单个类别）
    · 模型权重（每个权重矩阵一项，来自 model_best.pt）
选中"模型权重"时出现第二个下拉菜单，可以按神经元 / 滤波器细分。
数据全部从 run 目录读取：confusion.json、data_meta.json、model_best.pt。


接口（主线程调用）：
    clear()            清空（开始新训练时）
    set_run(run_dir)   载入某次运行的结果，成功返回 True
    retranslate()      切换语言后按当前选项重新生成下拉菜单与图
"""
import json
from pathlib import Path


import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtWidgets import (
    QComboBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget, QPushButton,
)


try:
    import pyqtgraph as pg
except ImportError:
    pg = None


from i18n.translate import T
from ui.build_training_charts import (
    GOOD_COLOR, PERCENT_LABEL, TRAIN_COLOR, VAL_COLOR,
    class_ticks, per_class_recall_precision,
)


from ui.regression_result_items import add_regression_items


ANNOTATE_MAX = 20
MAX_WEIGHT_SIDE = 2000
MAX_WEIGHT_ITEMS = 40
MAX_UNIT_ITEMS = 256
MAX_TILES = 100
WEIGHT_COLORMAP = "CET-D1"



def _colormap(name, fallback="viridis"):
    try:
        return pg.colormap.get(name)
    except Exception:
        return pg.colormap.get(fallback)



# ---------- 纯数组辅助（不依赖界面） ----------
def near_square(n):
    """把 n 分解成 h×w（h≤w），尽量接近正方形。"""
    h = int(np.floor(np.sqrt(n)))
    while h > 1 and n % h:
        h -= 1
    return max(h, 1), n // max(h, 1)



def infer_image_shape(in_features, x_shape):
    """由样本形状还原 (c, h, w)；对不上返回 None。"""
    if not x_shape:
        return None
    dims = [int(d) for d in x_shape]
    for k in range(1, len(dims) + 1):
        suffix = dims[-k:]
        if int(np.prod(suffix)) == in_features:
            if len(suffix) == 1:
                h, w = near_square(in_features)
                return 1, h, w
            if len(suffix) == 2:
                return 1, suffix[0], suffix[1]
            if len(suffix) == 3:
                return tuple(suffix)
            return None
    return None



def tile_grid(tiles, cols, pad=1):
    """把若干同形状的二维小图拼成一张大图，间隙填 0。"""
    th, tw = tiles[0].shape
    rows = int(np.ceil(len(tiles) / cols))
    canvas = np.zeros((rows * th + (rows - 1) * pad,
                       cols * tw + (cols - 1) * pad), dtype=float)
    origins = []
    for k, tile in enumerate(tiles):
        r, c = divmod(k, cols)
        y, x = r * (th + pad), c * (tw + pad)
        canvas[y:y + th, x:x + tw] = tile
        origins.append((x, y))
    return canvas, origins, (th, tw)



def neuron_image(row, shape):
    """一个神经元的权重行 → 二维图；多通道时各通道横向并排。"""
    c, h, w = shape
    channels = np.asarray(row, dtype=float).reshape(c, h, w)
    if c == 1:
        return channels[0]
    return tile_grid(list(channels), cols=c)[0]



class TrainingResults(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        pg.setConfigOptions(antialias=True, background="w", foreground="k")
        self._run_dir = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)


        top = QHBoxLayout()
        self._chart_label = QLabel(T("结果图："))
        top.addWidget(self._chart_label)
        self._combo = QComboBox()
        self._combo.setMinimumWidth(420)
        top.addWidget(self._combo)
        self._unit_label = QLabel(T("查看："))
        top.addWidget(self._unit_label)
        self._unit_combo = QComboBox()
        self._unit_combo.setMinimumWidth(240)
        top.addWidget(self._unit_combo)
        self.rgb_mode = QComboBox()
        self.rgb_mode.addItems([T("RGB 均值"), 'R', 'G', 'B'])
        self.rgb_mode.currentIndexChanged.connect(self._on_unit)
        self.overlay_button = QPushButton(T("叠加图片…"))
        from ui.image_diagnostics import overlay
        self.overlay_button.clicked.connect(lambda: overlay(self))
        top.addWidget(self.rgb_mode)
        top.addWidget(self.overlay_button)
        top.addStretch()
        layout.addLayout(top)


        self._glw = pg.GraphicsLayoutWidget()
        layout.addWidget(self._glw, 1)
        self._items = []
        self._x_shape = None
        self._combo.currentIndexChanged.connect(self._on_select)
        self._unit_combo.currentIndexChanged.connect(self._on_unit)
        self.clear()


    # ---------- 对外接口 ----------
    def clear(self):
        self._run_dir = None
        self._items = []
        self._x_shape = None
        for combo in (self._combo, self._unit_combo):
            combo.blockSignals(True)
            combo.clear()
            combo.blockSignals(False)
        self.rgb_mode.hide()
        self.overlay_button.hide()
        self._set_unit_visible(False)
        self._message(T("训练结束后，这里显示测试集结果和模型权重。"))


    def retranslate(self):
        """切换语言：按当前语言重建下拉菜单与图，并尽量保持原来的选择。"""
        self.rgb_mode.setItemText(0, T("RGB 均值"))
        self.overlay_button.setText(T("叠加图片…"))
        self._chart_label.setText(T("结果图："))
        self._unit_label.setText(T("查看："))
        if self._run_dir is None:
            self.clear()
            return
        index = self._combo.currentIndex()
        unit = self._unit_combo.currentIndex()
        if not self.set_run(self._run_dir):
            return
        if 0 < index < self._combo.count():
            self._combo.setCurrentIndex(index)
        if 0 < unit < self._unit_combo.count():
            self._unit_combo.setCurrentIndex(unit)


    def set_run(self, run_dir):
        run_dir = Path(run_dir)
        self._run_dir = run_dir
        self.rgb_mode.hide()
        self.overlay_button.hide()
        self._items = []
        names, test, num_classes = None, None, None
        conf_path = run_dir / "confusion.json"
        if conf_path.is_file():
            try:
                data = json.loads(conf_path.read_text(encoding="utf-8"))
                names = data.get("class_names")
                test = data.get("test")
                num_classes = data.get("num_classes")
            except Exception:
                test = None
        self._x_shape = self._read_x_shape(run_dir)
        if test and num_classes == 10 and self._x_shape == [3, 32, 32]:
            from training.data.vision import resolved_names
            try:
                meta = json.loads((run_dir / "data_meta.json").read_text(encoding="utf-8"))
                names = resolved_names(names, meta.get("fingerprint"))
            except (OSError, ValueError):
                pass
        if (run_dir/"diagnostics.npz").is_file():
            from ui.structured import attach
            attach(self,run_dir)


        if test and test.get("matrix") is not None:
            matrix = np.asarray(test["matrix"], dtype=float)
            self._add_item(T("测试集混淆矩阵"),
                           lambda unit, m=matrix, n=names: self._draw_confusion(m, n))
            self._add_item(T("测试集各类别召回率 / 准确率"),
                           lambda unit, m=matrix, n=names: self._draw_bars(m, n))
            if test.get("mean_prob") is not None:
                prob = np.asarray(test["mean_prob"], dtype=float)
                self._add_item(T("测试集推理结果热力图（平均预测概率）"),
                               lambda unit, p=prob, n=names: self._draw_probability(p, n))
            self.add_saliency(test.get("saliency"), names, test.get("saliency_counts"))


        reg = self._read_regression(run_dir)
        if reg:
            add_regression_items(self, reg)


        weights = self._load_weights(run_dir)
        linear_idx = [k for k, w in enumerate(weights) if w["kind"] == "linear"]
        last_linear = linear_idx[-1] if linear_idx else None
        for k, entry in enumerate(weights):
            labels = None
            if entry["kind"] in ("linear", "conv"):
                out = entry["array"].shape[0]
                if (entry["kind"] == "linear" and k == last_linear
                        and num_classes and out == num_classes):
                    labels = [T("神经元 {} · 类别 {}", i, names[i] if names else i)
                              for i in range(min(out, MAX_UNIT_ITEMS))]
                elif entry["kind"] == "linear":
                    labels = [T("神经元 {}", i)
                              for i in range(min(out, MAX_UNIT_ITEMS))]
                else:
                    labels = [T("滤波器 {}", i)
                              for i in range(min(out, MAX_UNIT_ITEMS))]
            entry["labels"] = labels
            suffix = T("（可按神经元/滤波器细分）") if labels else ""
            self._add_item(T("模型权重 · {}  {}{}", entry["name"], entry["shape"], suffix),
                           lambda unit, e=entry: self._draw_weight(e, unit),
                           units=labels)


        self._combo.blockSignals(True)
        self._combo.clear()
        for item in self._items:
            self._combo.addItem(item["title"])
        self._combo.blockSignals(False)


        if not self._items:
            self._set_unit_visible(False)
            self._message(T("该次运行没有可显示的测试集结果或权重。"))
            return False
        self._combo.setCurrentIndex(0)
        self._on_select(0)
        return True


    # ---------- 选择与绘制 ----------
    def _add_item(self, title, draw, units=None):
        self._items.append({"title": title, "draw": draw, "units": units})


    def _set_unit_visible(self, visible):
        self._unit_label.setVisible(visible)
        self._unit_combo.setVisible(visible)


    def _on_select(self, index):
        if not (0 <= index < len(self._items)):
            return
        units = self._items[index]["units"]
        self._unit_combo.blockSignals(True)
        self._unit_combo.clear()
        if units:
            numeric=self._items[index]["title"] in ("Forecasting","Multioutput Regression","时间序列预测","多输出回归")
            self._unit_combo.addItem(("前 4 项" if T("训练完成")=="训练完成" else "First 4") if numeric and len(units)>4 else T("全部（网格）"))
            for label in units:
                self._unit_combo.addItem(label)
        self._unit_combo.blockSignals(False)
        self._set_unit_visible(bool(units))
        self._render()


    def _on_unit(self, _index):
        self._render()


    def _render(self):
        index = self._combo.currentIndex()
        if not (0 <= index < len(self._items)):
            return
        item = self._items[index]
        unit = (self._unit_combo.currentIndex() - 1) if item["units"] else -1
        self.rgb_mode.setVisible("rgb" in item)
        self.overlay_button.setVisible("rgb" in item and unit >= 0)
        try:
            item["draw"](unit)
        except Exception as exc:
            self._message(T("绘图出错：{}: {}", type(exc).__name__, exc))


    def _message(self, text):
        self._glw.clear()
        plot = self._glw.addPlot()
        item = pg.TextItem(text, color=(120, 120, 120), anchor=(0.5, 0.5))
        plot.addItem(item)
        item.setPos(0.5, 0.5)
        plot.setXRange(0, 1)
        plot.setYRange(0, 1)
        plot.hideAxis("left")
        plot.hideAxis("bottom")


    def _new_plot(self, title):
        self._glw.clear()
        plot = self._glw.addPlot()
        for axis in ("left", "bottom"):
            plot.getAxis(axis).enableAutoSIPrefix(False)
        plot.setTitle(title)
        return plot


    def _matrix_plot(self, values, levels, cmap, title, class_names,
                     annotate, colorbar_label, x_label, y_label,
                     lock_aspect=True, class_axes=True, hide_axes=False):
        plot = self._new_plot(title)
        rows, cols = values.shape
        image = pg.ImageItem()
        image.setImage(values.T, levels=levels)
        image.setLookupTable(cmap.getLookupTable(0.0, 1.0, 256))
        image.setRect(QRectF(0, 0, cols, rows))
        plot.addItem(image)
        plot.invertY(True)
        plot.setAspectLocked(lock_aspect)
        plot.setRange(xRange=(0, cols), yRange=(0, rows), padding=0.02)
        if hide_axes:
            plot.hideAxis("left")
            plot.hideAxis("bottom")
        else:
            plot.setLabel("bottom", x_label)
            plot.setLabel("left", y_label)
            if class_axes:
                plot.getAxis("bottom").setTicks(class_ticks(cols, class_names))
                plot.getAxis("left").setTicks(class_ticks(rows, class_names))
        if annotate is not None and rows <= ANNOTATE_MAX and cols <= ANNOTATE_MAX:
            lo, hi = levels
            span = (hi - lo) or 1.0
            for i in range(rows):
                for j in range(cols):
                    shade = (values[i, j] - lo) / span
                    text = pg.TextItem(annotate[i][j],
                                       color="w" if shade < 0.6 else "k",
                                       anchor=(0.5, 0.5))
                    plot.addItem(text)
                    text.setPos(j + 0.5, i + 0.5)
        try:
            bar = pg.ColorBarItem(values=levels, colorMap=cmap,
                                  interactive=False, label=colorbar_label)
            bar.setImageItem(image, insert_in=plot)
        except Exception:
            pass
        return plot


    def _draw_confusion(self, matrix, names):
        row_sum = matrix.sum(axis=1, keepdims=True)
        norm = np.divide(matrix, row_sum, out=np.zeros_like(matrix),
                         where=row_sum > 0)
        annotate = [[str(int(v)) for v in row] for row in matrix]
        self._matrix_plot(
            norm, (0.0, 1.0), _colormap("viridis"),
            T("测试集混淆矩阵（颜色=按行归一化，数字=样本数）"), names, annotate,
            T("占该真实类别比例"), T("预测类别"), T("真实类别"))


    def _draw_probability(self, prob, names):
        annotate = [[f"{v * 100:.0f}" for v in row] for row in prob]
        self._matrix_plot(
            prob, (0.0, 1.0), _colormap("viridis"),
            T("测试集推理结果热力图（行=真实类别，列=预测类别，值=平均预测概率 %）"),
            names, annotate, T("平均预测概率"), T("预测类别"), T("真实类别"))


    def _draw_bars(self, matrix, names):
        recall, precision, accuracy = per_class_recall_precision(matrix)
        n = len(recall)
        plot = self._new_plot(
            T("测试集各类别召回率（蓝）/ 准确率（橙）  虚线=整体准确率"))
        xs = np.arange(n) + 0.5
        plot.addItem(pg.BarGraphItem(x=xs - 0.2, height=recall * 100, width=0.38,
                                     brush=TRAIN_COLOR))
        plot.addItem(pg.BarGraphItem(x=xs + 0.2, height=precision * 100, width=0.38,
                                     brush=VAL_COLOR))
        plot.addItem(pg.InfiniteLine(
            pos=accuracy * 100, angle=0,
            pen=pg.mkPen(GOOD_COLOR, width=1.5, style=Qt.PenStyle.DashLine),
            label=T("整体 acc {}%", f"{accuracy * 100:.2f}"),
            labelOpts={"position": 0.95, "color": GOOD_COLOR}))
        if n <= ANNOTATE_MAX:
            for i in range(n):
                for x, v in ((xs[i] - 0.2, recall[i]), (xs[i] + 0.2, precision[i])):
                    text = pg.TextItem(f"{v * 100:.0f}", color="k", anchor=(0.5, 1.0))
                    plot.addItem(text)
                    text.setPos(x, v * 100)
        plot.getAxis("bottom").setTicks(class_ticks(n, names))
        plot.setXRange(0, n, padding=0.02)
        plot.setYRange(0, 110, padding=0)
        plot.setLabel("bottom", T("类别"))
        plot.setLabel("left", T(PERCENT_LABEL))


    # ---------- 权重 ----------
    def add_saliency(self, values, names=None, counts=None):
        title = T("类别显著图（logit 对输入的平均梯度）")
        if values is None:
            self._add_item(title, lambda unit: self._message(
                T("未保存显著图。请用更新版重新评估测试集，并检查输入大小。")))
            return
        sal = np.asarray(values, dtype=float)
        labels = []
        for i in range(len(sal)):
            name = names[i] if names and i < len(names) else i
            label = T("类别 {}", name)
            if counts is not None and i < len(counts):
                label += f"  n={int(counts[i])}"
            labels.append(label)
        if sal.ndim == 4 and sal.shape[1] == 3:
            from ui.image_diagnostics import attach_rgb
            attach_rgb(self, sal, labels)
            return
        self._add_item(title, lambda unit: self._draw_saliency(sal, labels, unit),
                       units=labels)

    def _draw_saliency(self, sal, labels, unit):
        n = sal.shape[0]
        sample_shape = tuple(sal.shape[1:])
        if len(sample_shape) == 1:
            # One row per class. Adjacent columns are feature indices, not pixels.
            image = sal if unit < 0 else sal[unit:unit+1]
            limit = float(np.max(np.abs(image))) or 1.0
            plot = self._matrix_plot(
                image, (-limit, limit), _colormap(WEIGHT_COLORMAP),
                T("类别显著图（logit 对输入的平均梯度）"), None, None,
                T("梯度"), T("特征索引"), "", lock_aspect=False, class_axes=False)
            shown = labels if unit < 0 else [labels[unit]]
            plot.getAxis("left").setTicks([[(i + 0.5, v) for i, v in enumerate(shown)]])
            if image.shape[1] <= 32:
                plot.getAxis("bottom").setTicks([[(j + 0.5, str(j)) for j in range(image.shape[1])]])
            return
        if len(sample_shape) == 3:
            shape = sample_shape
        elif len(sample_shape) == 2:
            shape = (1,) + sample_shape
        else:
            shape = (1,) + near_square(int(np.prod(sample_shape)))
        rows = sal.reshape(n, -1)
        title = T("类别显著图（该类别 logit 对输入的平均梯度，颜色关于 0 对称）")
        if unit >= 0:
            image = neuron_image(rows[unit], shape)
            limit = float(np.max(np.abs(image))) or 1.0
            self._matrix_plot(
                image, (-limit, limit), _colormap(WEIGHT_COLORMAP),
                f"{title} · {labels[unit]}  |g|max={limit:.3g}",
                None, None, T("梯度"), "", "", lock_aspect=True, hide_axes=True)
            return
        count = min(n, MAX_TILES)
        tiles = [neuron_image(rows[i], shape) for i in range(count)]
        cols = 5 if count == 10 else int(np.ceil(np.sqrt(count)))
        if count < n:
            title += T("（仅显示前 {} 个）", count)
        self._show_tiles(tiles, labels[:count], title, cols, mag_name="g",
                         bar_label=T("梯度"))


    def _draw_weight(self, entry, unit):
        kind = entry["kind"]
        if kind == "linear":
            self._draw_linear(entry, unit)
        elif kind == "conv":
            self._draw_conv(entry, unit)
        else:
            self._draw_matrix_weight(entry)


    def _show_tiles(self, tiles, labels, title, cols, mag_name="w", bar_label=None):
        """把一组同形状小图拼成网格显示（对称色标，间隙为 0）。"""
        canvas, origins, (th, tw) = tile_grid(tiles, cols)
        limit = float(np.max(np.abs(canvas))) or 1.0
        plot = self._matrix_plot(
            canvas, (-limit, limit), _colormap(WEIGHT_COLORMAP),
            f"{title}  |{mag_name}|max={limit:.3g}", None, None,
            bar_label or T("权重值"), "", "",
            lock_aspect=True, hide_axes=True)
        if labels is not None and len(tiles) <= ANNOTATE_MAX:
            for (x, y), label in zip(origins, labels):
                text = pg.TextItem(label, color="k", anchor=(0, 0),
                                   fill=(255, 255, 255, 170))
                plot.addItem(text)
                text.setPos(x, y)


    def _draw_linear(self, entry, unit):
        array = entry["array"]
        out, inner = array.shape
        shape = infer_image_shape(inner, self._x_shape)
        if shape is not None:
            how = T("还原为输入形状 {}×{}×{}", shape[0], shape[1], shape[2])
        else:
            shape = (1,) + near_square(inner)
            how = T("输入 {} 维无图像含义，按 {}×{} 排列（仅作可视化）",
                    inner, shape[1], shape[2])
        labels = entry.get("labels") or [T("神经元 {}", i) for i in range(out)]
        name = entry["name"]
        if unit >= 0:
            image = neuron_image(array[unit], shape)
            limit = float(np.max(np.abs(image))) or 1.0
            self._matrix_plot(
                image, (-limit, limit), _colormap(WEIGHT_COLORMAP),
                f"{name} · {labels[unit]}  {how}  |w|max={limit:.3g}",
                None, None, T("权重值"), "", "", lock_aspect=True, hide_axes=True)
            return
        count = min(out, MAX_TILES)
        tiles = [neuron_image(array[i], shape) for i in range(count)]
        cols = int(np.ceil(np.sqrt(count)))
        extra = "" if count == out else T("（仅显示前 {} 个）", count)
        self._show_tiles(tiles, labels[:count],
                         T("{} · 全部 {} 个神经元{}  {}", name, out, extra, how), cols)


    def _draw_conv(self, entry, unit):
        array = entry["array"]
        if array.ndim == 3:
            array = array[:, :, None, :]
        out, in_ch, kh, kw = array.shape
        labels = entry.get("labels") or [T("滤波器 {}", i) for i in range(out)]
        name = entry["name"]
        if unit >= 0:
            tiles = [array[unit, j] for j in range(in_ch)]
            cols = int(np.ceil(np.sqrt(len(tiles))))
            self._show_tiles(
                tiles, [T("通道 {}", j) for j in range(in_ch)],
                T("{} · {}  {} 个输入通道 × {}×{} 核", name, labels[unit], in_ch, kh, kw),
                cols)
            return
        if in_ch == 1:
            count = min(out, MAX_TILES)
            tiles = [array[i, 0] for i in range(count)]
            cols = int(np.ceil(np.sqrt(count)))
            shown = labels[:count]
        else:
            in_cap = min(in_ch, 16)
            out_cap = max(1, min(out, MAX_TILES // in_cap))
            tiles = [array[i, j] for i in range(out_cap) for j in range(in_cap)]
            cols = in_cap
            shown = None
            count = out_cap
        extra = "" if count == out else T("（仅显示前 {} 个滤波器）", count)
        tail = "" if in_ch == 1 else T("（行=滤波器，列=输入通道，最多 16 列）")
        self._show_tiles(tiles, shown,
                         T("{} · 全部滤波器{}  {}×{} 核", name, extra, kh, kw) + tail,
                         cols)


    def _draw_matrix_weight(self, entry):
        array = entry["array"]
        step_r = max(1, int(np.ceil(array.shape[0] / MAX_WEIGHT_SIDE)))
        step_c = max(1, int(np.ceil(array.shape[1] / MAX_WEIGHT_SIDE)))
        shown = array[::step_r, ::step_c]
        limit = float(np.max(np.abs(shown))) or 1.0
        note = ("" if (step_r, step_c) == (1, 1)
                else T("（已按步长 {}×{} 抽样）", step_r, step_c))
        self._matrix_plot(
            shown, (-limit, limit), _colormap(WEIGHT_COLORMAP),
            T("权重 · {}  形状 {}", entry["name"], entry["shape"])
            + f"  |w|max={limit:.3g}{note}",
            None, None, T("权重值"), T("输入维度（列）"), T("输出维度（行）"),
            lock_aspect=False, class_axes=False)


    # ---------- 读取 ----------
    @staticmethod
    def _read_regression(run_dir):
        path = run_dir / "regression.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None


    @staticmethod
    def _read_x_shape(run_dir):
        path = run_dir / "data_meta.json"
        if not path.is_file():
            return None
        try:
            shape = json.loads(path.read_text(encoding="utf-8")).get("x_shape")
            return [int(d) for d in shape] if shape else None
        except Exception:
            return None


    @staticmethod
    def _load_weights(run_dir):
        """读取 model_best.pt，返回 [{name, kind, array, shape}]。"""
        path = run_dir / "model_best.pt"
        if not path.is_file():
            return []
        try:
            import torch
            state = torch.load(path, map_location="cpu", weights_only=True)
        except Exception:
            return []
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        result = []
        for name, tensor in state.items():
            if not hasattr(tensor, "ndim") or tensor.ndim < 2:
                continue
            array = tensor.detach().cpu().numpy().astype(float)
            shape = "×".join(str(s) for s in array.shape)
            is_weight = name.split(".")[-1] == "weight"
            if is_weight and array.ndim == 2:
                kind = "linear"
            elif is_weight and array.ndim in (3, 4):
                kind = "conv"
            else:
                kind = "matrix"
                array = array.reshape(array.shape[0], -1)
            result.append({"name": name, "kind": kind, "array": array,
                           "shape": shape})
            if len(result) >= MAX_WEIGHT_ITEMS:
                break
        return result



class _NoResults(QLabel):
    def __init__(self, parent=None):
        super().__init__(T("未安装 pyqtgraph，无法显示训练结果图。"), parent)


    def clear(self): pass
    def set_run(self, run_dir): return False
    def retranslate(self): pass



def create_training_results(parent=None):
    return TrainingResults(parent) if pg is not None else _NoResults(parent)