"""推理页（第六页签）：选择运行目录与权重 → 重建模型 → 复现评估 / 外部文件预测。


后端见 inference/predictor.py（模型与评估）与 inference/inputs.py（外部文件读取与预处理）。
耗时操作放后台线程（_TaskWorker），界面只做展示。
"""
from core.privacy import sanitize
from pathlib import Path


import numpy as np
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QBrush, QColor, QFontDatabase
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QMessageBox, QPlainTextEdit, QPushButton, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QFrame, QScrollArea, QWidget
)


from i18n.translate import T
from inference.inputs import ARRAY_SUFFIXES, IMAGE_SUFFIXES, InputError, load_inputs
from inference.predictor import InferenceError, Predictor
from inference.export import export_evaluation, export_predictions
from training import artifacts
from training.evaluation import format_confusion_matrix


MAX_TABLE_ROWS = 2000
WRONG_COLOR = QColor("#F8D7DA")
SEP = "    "
NORMALIZATION_LABELS = (
    ("divide_by_255", "除以 255"), ("flatten", "展平"), ("add_channel_dim", "补通道维"))
_SPLIT_NAMES = {"test": "测试集", "val": "验证集", "train": "训练集"}



class _TaskWorker(QThread):
    """在后台线程执行一个无参函数，结果经信号回到主线程。"""
    done = Signal(object)
    failed = Signal(str)


    def __init__(self, func, parent=None):
        super().__init__(parent)
        self._func = func


    def run(self):
        try:
            self.done.emit(self._func())
        except (InferenceError, InputError) as exc:
            self.failed.emit(sanitize(str(exc)))
        except Exception as exc:
            self.failed.emit(sanitize(str(exc)))



def build_inference_page(window):
    outer = QVBoxLayout(window.inference_page)
    outer.setContentsMargins(0, 0, 0, 0)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    content = QWidget()
    scroll.setWidget(content)
    outer.addWidget(scroll)
    layout = QVBoxLayout(content)


    window.inference_predictor = None
    window.inference_worker = None
    window.inference_files = []
    window.inference_last_eval = None
    window.inference_last_predict = None
    window.inference_summary = None
    window.inference_eval_empty = False
    window.inference_label_mode = "files"


    # ---- 模型选择 ----
    model_group = QGroupBox(window.tr("模型"))
    model_layout = QVBoxLayout(model_group)
    row = QHBoxLayout()
    row.addWidget(QLabel(window.tr("运行目录")))
    window.inference_run_combo = QComboBox()
    window.inference_run_combo.setMinimumWidth(340)
    row.addWidget(window.inference_run_combo, 1)
    window.inference_refresh_button = QPushButton(window.tr("刷新"))
    window.inference_browse_button = QPushButton(window.tr("浏览…"))
    row.addWidget(window.inference_refresh_button)
    row.addWidget(window.inference_browse_button)
    row.addWidget(QLabel(window.tr("权重")))
    window.inference_weights_combo = QComboBox()
    window.inference_weights_combo.addItem(window.tr("最佳权重（model_best.pt）"), "best")
    window.inference_weights_combo.addItem(window.tr("最近一轮（model_last.pt）"), "last")
    row.addWidget(window.inference_weights_combo)
    window.inference_load_button = QPushButton(window.tr("载入模型"))
    row.addWidget(window.inference_load_button)
    model_layout.addLayout(row)
    window.inference_info_label = QLabel(window.tr("尚未载入模型"))
    window.inference_info_label.setWordWrap(True)
    window.inference_info_label.setTextInteractionFlags(
        Qt.TextInteractionFlag.TextSelectableByMouse)
    model_layout.addWidget(window.inference_info_label)
    layout.addWidget(model_group)


    # ---- 复现评估 ----
    eval_group = QGroupBox(window.tr("复现评估（按训练时的数据声明重建划分）"))
    eval_layout = QVBoxLayout(eval_group)
    row = QHBoxLayout()
    row.addWidget(QLabel(window.tr("数据折")))
    window.inference_split_combo = QComboBox()
    window.inference_split_combo.addItem(window.tr("测试集"), "test")
    window.inference_split_combo.addItem(window.tr("验证集"), "val")
    window.inference_split_combo.addItem(window.tr("训练集"), "train")
    row.addWidget(window.inference_split_combo)
    window.inference_eval_button = QPushButton(window.tr("开始评估"))
    row.addWidget(window.inference_eval_button)
    window.rebind_button=QPushButton('Choose data…')
    window.rebind_button.clicked.connect(lambda:_run_evaluate(window,True))
    row.addWidget(window.rebind_button)
    window.inference_eval_export_button = QPushButton(window.tr("导出评估结果"))
    row.addWidget(window.inference_eval_export_button)
    window.forward_button=QPushButton('Export forward model')
    row.addWidget(window.forward_button)
    window.forward_button.clicked.connect(lambda:_forward_export(window))
    row.addStretch()
    eval_layout.addLayout(row)
    window.inference_eval_label = QLabel("")
    eval_layout.addWidget(window.inference_eval_label)
    window.inference_confusion_view = QPlainTextEdit()
    window.inference_confusion_view.setReadOnly(True)
    window.inference_confusion_view.setFont(
        QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
    window.inference_confusion_view.setMaximumHeight(210)
    window.inference_confusion_view.setMinimumHeight(150)
    window.inference_confusion_view.setLineWrapMode(
        QPlainTextEdit.LineWrapMode.NoWrap)
    eval_layout.addWidget(window.inference_confusion_view)
    import pyqtgraph as pg
    window.series_select=QComboBox()
    window.series_select.currentIndexChanged.connect(lambda *_:_render_evaluation(window))
    window.series_plot=pg.GraphicsLayoutWidget()
    window.series_plot.setBackground("white")
    window.series_plot.setMinimumHeight(285)
    for obj in (window.series_select,window.series_plot):
        eval_layout.addWidget(obj)
        obj.hide()
    window.inference_eval_table = QTableWidget()
    window.inference_eval_table.setMinimumHeight(180)
    eval_layout.addWidget(window.inference_eval_table, 1)
    layout.addWidget(eval_group, 3)


    # ---- 外部文件预测 ----
    file_group = QGroupBox(window.tr("外部文件预测（.npy / .npz / 图片）"))
    file_layout = QVBoxLayout(file_group)
    row = QHBoxLayout()
    window.inference_choose_button = QPushButton(window.tr("选择文件…"))
    row.addWidget(window.inference_choose_button)
    window.inference_invert_check = QCheckBox(
        window.tr("图片反色（白底黑字的图片请勾选；MNIST 是黑底白字）"))
    row.addWidget(window.inference_invert_check)
    window.inference_predict_button = QPushButton(window.tr("开始预测"))
    row.addWidget(window.inference_predict_button)
    window.inference_predict_export_button = QPushButton(window.tr("导出预测结果"))
    row.addWidget(window.inference_predict_export_button)
    row.addStretch()
    file_layout.addLayout(row)
    window.inference_file_label = QLabel(window.tr("尚未选择文件"))
    window.inference_file_label.setWordWrap(True)
    file_layout.addWidget(window.inference_file_label)
    window.inference_predict_table = QTableWidget()
    window.inference_predict_table.setMinimumHeight(140)
    file_layout.addWidget(window.inference_predict_table, 1)
    layout.addWidget(file_group, 2)


    # ---- 信号与初始状态 ----
    window.inference_refresh_button.clicked.connect(lambda: _refresh_runs(window))
    window.inference_browse_button.clicked.connect(lambda: _browse_run(window))
    window.inference_load_button.clicked.connect(lambda: _load_model(window))
    window.inference_eval_button.clicked.connect(lambda: _run_evaluate(window))
    window.inference_choose_button.clicked.connect(lambda: _choose_files(window))
    window.inference_predict_button.clicked.connect(lambda: _run_predict(window))
    window.inference_eval_export_button.clicked.connect(lambda: _export_eval(window))
    window.inference_predict_export_button.clicked.connect(lambda: _export_predict(window))


    _set_ready(window, False)
    _refresh_runs(window)



# ---------- 状态与辅助 ----------
def _forward_export(window):
    from inference.forward_export import export_forward
    p=window.inference_predictor
    zh=window.studio.zh
    def saved(path):
        msg=('已保存到运行目录的 reports/' if zh else 'Saved to run folder · reports/')+path.name
        window.statusBar().showMessage(msg,15000)
        window.log_view.appendPlainText(msg)
    _start_task(window,lambda:export_forward(p),saved,'正在验证模型…' if zh else 'Verifying Output…')


def _set_ready(window, ready):
    window.forward_button.setEnabled(ready)
    window.rebind_button.setEnabled(ready and window.inference_predictor is not None and
        window.inference_predictor.plan['data_source'].get('source') in ('numpy','csv','parquet','events'))
    for name in ("inference_eval_button", "inference_choose_button"):
        getattr(window, name).setEnabled(ready)
    window.inference_predict_button.setEnabled(ready and bool(window.inference_files))
    window.inference_eval_export_button.setEnabled(
        ready and window.inference_last_eval is not None)
    window.inference_predict_export_button.setEnabled(
        ready and window.inference_last_predict is not None)



def _busy(window, busy):
    window.inference_load_button.setEnabled(not busy)
    ready = window.inference_predictor is not None and not busy
    _set_ready(window, ready)



def _start_task(window, func, on_done, status):
    worker = _TaskWorker(func, window)
    window.inference_worker = worker
    _busy(window, True)
    window.statusBar().showMessage(status)


    def finish(result):
        _busy(window, False)
        window.statusBar().clearMessage()
        try:
            on_done(result)
        except Exception as exc:
            fail(str(exc))


    def fail(message):
        _busy(window, False)
        window.statusBar().clearMessage()
        import re
        zh=window.studio.zh
        msg=sanitize(message).splitlines()[0][:220] if message else ''
        if 'fingerprint' in msg.lower() or 'split changed' in msg.lower():
            msg='所选数据与训练记录不符，请重新选择原始数据。' if zh else 'Dataset mismatch. Choose the original training files.'
        elif 'no fingerprint' in msg.lower() and zh:
            msg='该历史记录没有数据指纹，无法验证重新选择的文件。仍可使用外部预测。'
        elif not msg or re.search('[一-鿿]',msg) and not zh:
            msg='请检查数据和输入形状。' if zh else 'Check the selected files, array keys and input shape.'
        QMessageBox.warning(window, window.tr("推理失败"), msg)


    worker.done.connect(finish)
    worker.failed.connect(fail)
    worker.start()



def _refresh_runs(window):
    combo = window.inference_run_combo
    current = combo.currentData()
    combo.clear()
    try:
        runs = artifacts.list_runs()
    except Exception:
        runs = []
    for run in runs:
        combo.addItem(Path(run).name, str(run))
    if current:
        index = combo.findData(current)
        if index < 0:
            combo.addItem(Path(current).name, current)
            index = combo.count() - 1
        combo.setCurrentIndex(index)


def select_run(window, run_dir):
    """训练结束后调用：刷新运行目录列表并选中指定的运行（不自动载入模型）。"""
    _refresh_runs(window)
    combo = window.inference_run_combo
    target = Path(run_dir).resolve()
    for i in range(combo.count()):
        data = combo.itemData(i)
        if data and Path(data).resolve() == target:
            combo.setCurrentIndex(i)
            return
    combo.addItem(target.name, str(target))
    combo.setCurrentIndex(combo.count() - 1)


def _browse_run(window):
    chosen = QFileDialog.getExistingDirectory(
        window, window.tr("选择运行目录"), "")
    if not chosen:
        return
    combo = window.inference_run_combo
    index = combo.findData(chosen)
    if index < 0:
        combo.addItem(Path(chosen).name, chosen)
        index = combo.count() - 1
    combo.setCurrentIndex(index)



def _fill_table(table, headers, rows, wrong_rows=()):
    table.clear()
    table.setColumnCount(len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setRowCount(len(rows))
    wrong = set(wrong_rows)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            item = QTableWidgetItem(str(value))
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if r in wrong:
                item.setBackground(QBrush(WRONG_COLOR))
            table.setItem(r, c, item)
    table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)



def _class_label(predictor, index):
    names = predictor.class_names
    index = int(index)
    return names[index] if names and 0 <= index < len(names) else str(index)



def _split_name(raw):
    return T(_SPLIT_NAMES.get(raw, raw))



def _clear_eval_views(window):
    window.inference_eval_label.setText("")
    window.inference_confusion_view.clear()
    window.inference_confusion_view.hide()
    window.series_plot.clear()
    window.series_plot.hide()
    window.series_select.hide()
    window.inference_eval_table.clear()
    window.inference_eval_table.setRowCount(0)



# ---------- 载入模型 ----------
def _load_model(window):
    run_dir = window.inference_run_combo.currentData()
    if not run_dir:
        QMessageBox.information(window, window.tr("推理"), window.tr("请先选择运行目录"))
        return
    weights = window.inference_weights_combo.currentData()
    window.inference_predictor = None
    _start_task(window, lambda: Predictor(run_dir, weights),
                lambda predictor: _on_model_loaded(window, predictor),
                window.tr("正在载入模型…"))



def _on_model_loaded(window, predictor):
    window.inference_predictor = predictor
    window.inference_summary = predictor.summary()
    window.inference_last_eval = None
    window.inference_last_predict = None
    window.inference_eval_empty = False
    window.inference_label_mode = "files"
    _render_info(window)
    _clear_eval_views(window)
    window.inference_predict_table.clear()
    window.inference_predict_table.setRowCount(0)
    _render_file_label(window)
    _set_ready(window, True)



def _render_info(window):
    predictor = window.inference_predictor
    info = window.inference_summary
    if predictor is None or info is None:
        window.inference_info_label.setText(T("尚未载入模型"))
        return
    flags = predictor.normalization
    steps = [T(label) for key, label in NORMALIZATION_LABELS if flags.get(key)]
    if predictor.structured:
        task = info["task"]+" / "+info["loss"]
    elif info["task"] == "cls":
        task = T("分类（{}，{} 类）", info["loss"], info["num_classes"])
    else:
        task = T("回归（{}）", info["loss"])
    weights = T("最佳权重") if info["weights"] == "best" else T("最近一轮权重")
    epoch = T("（第 {} 轮）", info["trained_epoch"]) if info["trained_epoch"] else ""
    if predictor.data_meta.get("series"):
        steps.append("仅训练集拟合，结果恢复原单位" if window.studio.zh else "Train-only scaling · results in original units")
    steps_text = T("、").join(steps) or T("无")
    line1 = SEP.join((T("运行：{}", Path(info["run_dir"]).name),
                      T("权重：{}{}", weights, epoch)))
    line2 = SEP.join((T("任务：{}", task), T("参数量：{}", f"{info['params']:,}")))
    line3 = SEP.join((T("输入形状：{}", info["x_shape"]),
                      T("训练预处理：{}", steps_text)))
    line2+='  ·  Output '+str(info['output_kind'])
    if predictor.needs_binding():
        line3+=('  ·  复评时请选择原始数据' if window.studio.zh else '  ·  Choose original data to evaluate')
    window.inference_info_label.setText(f"{line1}\n{line2}\n{line3}")



# ---------- 复现评估 ----------
def _run_evaluate(window,choose=False):
    predictor=window.inference_predictor
    if predictor is None:return
    split=window.inference_split_combo.currentData()
    binding=None
    if choose or predictor.needs_binding():
        from ui.rebind import choose_binding
        binding=choose_binding(window,predictor.plan['data_source']['source'])
        if binding is None:return
    window.inference_last_eval=None
    window.inference_eval_empty=False
    _render_evaluation(window)
    _start_task(window, lambda: predictor.evaluate_split(split,binding=binding),
                lambda report: _show_evaluation(window, predictor, report),
                window.tr("正在评估…"))



def _show_evaluation(window, predictor, report):
    window.inference_last_eval = report
    _render_info(window)
    window.inference_eval_empty = report is None
    _set_ready(window, True)
    _render_evaluation(window)



def _render_evaluation(window):
    predictor = window.inference_predictor
    report = window.inference_last_eval
    label, table = window.inference_eval_label, window.inference_eval_table
    view = window.inference_confusion_view
    if report is None or predictor is None:
        _clear_eval_views(window)
        if window.inference_eval_empty:
            label.setText(T("该数据折为空（本次训练没有这一折）"))
        return
    if report["task"] in ("forecasting","multioutput_regression"):
        from ui.series_view import evaluate
        return evaluate(window,report,_fill_table)
    window.series_plot.hide()
    window.series_select.hide()
    view.setVisible(report["task"]=="cls" and "scores" not in report)
    split = _split_name(report["split"])
    shown = min(report["n"], MAX_TABLE_ROWS)
    note = T("（表格仅显示前 {} 行）", shown) if report["n"] > shown else ""
    if "scores" in report:
        label.setText(split+"    "+"   ".join(f"{k} {v:.4g}" for k,v in report["scores"].items()))
        view.clear()
        fmt=lambda a:np.array2string(np.asarray(a),precision=3,threshold=8,max_line_width=150).replace("\n"," ")
        _fill_table(table,["#","Target","Prediction"],[(i,fmt(report["y_true"][i]),fmt(report["y_pred"][i])) for i in range(shown)])
        return
    if report["task"] == "cls":
        parts = [T("{}：样本 {}", split, report["n"]),
                 T("准确率 {}", f"{report['acc'] * 100:.2f}%")]
        if note:
            parts.append(note)
        label.setText(SEP.join(parts))
        view.setPlainText(format_confusion_matrix(
            report["confusion"], report["class_names"], zh=window.studio.zh))
        y_true, y_pred, probs = report["y_true"], report["y_pred"], report["probs"]
        rows, wrong = [], []
        for i in range(shown):
            ok = y_true[i] == y_pred[i]
            if not ok:
                wrong.append(i)
            rows.append((i, _class_label(predictor, y_true[i]),
                         _class_label(predictor, y_pred[i]),
                         f"{probs[i, y_pred[i]]:.3f}", "✓" if ok else "✗"))
        headers = [T("序号"), T("真实"), T("预测"), T("置信度"), T("结果")]
        _fill_table(table, headers, rows, wrong)
    else:
        metrics = [f"{k.upper()} {report[k]:.4f}" for k in ("mae", "mse", "r2")
                   if isinstance(report.get(k), (int, float))]
        parts = [T("{}：样本 {}", split, report["n"])] + metrics
        if note:
            parts.append(note)
        label.setText(SEP.join(parts))
        view.setPlainText(T("（回归任务没有混淆矩阵）"))
        rows = [(i, f"{report['y_true'][i]:.4f}", f"{report['y_pred'][i]:.4f}",
                 f"{report['y_pred'][i] - report['y_true'][i]:+.4f}")
                for i in range(shown)]
        _fill_table(table, [T("序号"), T("真实"), T("预测"), T("误差")], rows)



# ---------- 外部文件预测 ----------
def _choose_files(window):
    suffixes = " ".join(f"*{s}" for s in sorted(ARRAY_SUFFIXES | IMAGE_SUFFIXES))
    files, _ = QFileDialog.getOpenFileNames(
        window, window.tr("选择输入文件"), "",
        f"{window.tr('数据与图片')} ({suffixes});;{window.tr('全部文件')} (*)")
    if not files:
        return
    window.inference_files = files
    window.inference_label_mode = "files"
    _render_file_label(window)
    _set_ready(window, window.inference_predictor is not None)



def _render_file_label(window):
    if window.inference_label_mode == "predict" and window.inference_last_predict:
        return
    files = window.inference_files
    if not files:
        window.inference_file_label.setText(T("尚未选择文件"))
        return
    names = ", ".join(Path(f).name for f in files[:3])
    more = T(" 等 {} 个文件", len(files)) if len(files) > 3 else ""
    window.inference_file_label.setText(T("已选择：{}{}", names, more))



def _run_predict(window):
    predictor = window.inference_predictor
    files = list(window.inference_files)
    invert = window.inference_invert_check.isChecked()
    from PySide6.QtWidgets import QInputDialog,QMessageBox
    from training.data.archive import inspect_npz,role
    keys={}
    for file in files:
        if str(file).lower().endswith(".npz"):
            try:headers=inspect_npz(file)
            except Exception:
                QMessageBox.warning(window,"NPZ","Invalid archive")
                return
            options=[k for k in headers if role(k)[1]!="y"]
            if 'qs_series' in headers:
                options=[k for k in options if k.startswith('x_') or k=='latest_window']
            if not options:return
            if len(options)>1:
                idx=next((i for i,k in enumerate(options) if role(k)[0]=="test"),0)
                key,ok=QInputDialog.getItem(window,"NPZ","Input array",options,idx,False)
                if not ok:return
            else:key=options[0]
            keys[str(Path(file))]=key


    def task():
        inputs = load_inputs(files, predictor.normalization,
                             predictor.data_meta.get("x_shape"), invert=invert,keys=keys)
        result=predictor.predict(inputs["X"])
        if predictor.data_meta.get("series"):
            from training.data.series import restore
            result["pred"]=restore(result["pred"],predictor.data_meta["series"])
        return inputs, result


    _start_task(window, task,
                lambda result: _show_predictions(window, predictor, *result),
                window.tr("正在预测…"))



def _show_predictions(window, predictor, inputs, output):
    window.inference_last_predict = (inputs, output)
    window.inference_label_mode = "predict"
    _set_ready(window, True)
    _render_predictions(window)



def _render_predictions(window):
    predictor = window.inference_predictor
    last = window.inference_last_predict
    if predictor is None or last is None:
        return
    inputs, output = last
    names, labels, notes = inputs["names"], inputs["labels"], inputs["notes"]
    shown = min(len(names), MAX_TABLE_ROWS)
    extra = SEP + T("；").join(T(n) for n in notes) if notes else ""
    if predictor.is_cls:
        probs, pred = output["probs"], output["pred"]
        headers = [T("来源"), T("预测"), T("置信度"), "Top-3"]
        if labels is not None:
            headers.append(T("真实"))
        rows, wrong = [], []
        for i in range(shown):
            top = np.argsort(probs[i])[::-1][:3]
            top_text = ", ".join(f"{_class_label(predictor, k)} ({probs[i, k]:.2f})"
                                 for k in top)
            row = [names[i], _class_label(predictor, pred[i]),
                   f"{probs[i, pred[i]]:.3f}", top_text]
            if labels is not None:
                row.append(_class_label(predictor, labels[i]))
                if int(labels[i]) != int(pred[i]):
                    wrong.append(i)
            rows.append(row)
        _fill_table(window.inference_predict_table, headers, rows, wrong)
        summary = T("共 {} 个样本", len(names))
        if labels is not None:
            acc = float((np.asarray(labels).astype(int) == pred).mean())
            summary += T("，相对文件内标签的准确率 {}", f"{acc * 100:.2f}%")
    else:
        values = output["pred"].reshape(len(names), -1)
        if predictor.task in ("forecasting","multioutput_regression"):
            from training.data.series import columns
            headers=columns(output["pred"].shape[1:],predictor.data_meta.get("series"))
            _fill_table(window.inference_predict_table,[T("来源")]+headers,
                [[names[i]]+[f"{v:.5g}" for v in values[i]] for i in range(shown)])
            window.inference_predict_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
            window.inference_file_label.setText(T("共 {} 个样本",len(names))+extra)
            return
        rows = [(names[i], np.array2string(values[i], precision=4))
                for i in range(shown)]
        _fill_table(window.inference_predict_table, [T("来源"), T("预测值")], rows)
        summary = T("共 {} 个样本", len(names))
    window.inference_file_label.setText(summary + extra)



def retranslate_inference_page(window):
    """切换语言时重绘由程序拼出的文字（信息栏、评估结果、预测结果、文件栏）。"""
    if not hasattr(window, "inference_info_label"):
        return
    _render_info(window)
    _render_evaluation(window)
    if window.inference_label_mode == "predict" and window.inference_last_predict:
        _render_predictions(window)
    else:
        _render_file_label(window)


# ---------- 导出 ----------
def _export_eval(window):
    predictor, report = window.inference_predictor, window.inference_last_eval
    if predictor is None or report is None:
        return
    zh = window.studio.zh
    _start_task(window, lambda: export_evaluation(predictor, report, zh=zh),
                lambda files: _on_exported(window, files), window.tr("正在导出…"))



def _export_predict(window):
    predictor, last = window.inference_predictor, window.inference_last_predict
    if predictor is None or last is None:
        return
    inputs, output = last
    _start_task(window, lambda: export_predictions(predictor, inputs, output),
                lambda files: _on_exported(window, files), window.tr("正在导出…"))



def _on_exported(window, files):
    names = "\n".join(f"· {Path(f).name}" for f in files)
    QMessageBox.information(
        window, window.tr("导出完成"),
        f"{T('已保存到：{}', str(Path(files[0]).parent))}\n\n{names}")