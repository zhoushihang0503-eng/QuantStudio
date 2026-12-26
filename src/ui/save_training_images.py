"""训练结束后把训练过程图和训练结果图保存到 <run_dir>/reports/。必须在主线程调用。

过程图：从界面上的 TrainingCharts 逐幅导出（含批内损失图）。
结果图：用屏幕外的临时 TrainingResults 载入运行目录后逐项导出，不切换界面页面。
"""
import re
from pathlib import Path

import pyqtgraph as pg
import pyqtgraph.exporters  # noqa: F401  注册 ImageExporter
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QProgressDialog

from core import paths
from ui.build_training_results import TrainingResults

PLOT_WIDTH = 1600
RESULT_WIDTH = 1500
RESULT_SIZE = (1400, 1000)
from i18n.translate import T


def _pump():
    for _ in range(4):
        QApplication.processEvents()


def _slug(text, limit=40):
    text = re.sub(r'[\\/:*?"<>|（）()\s·,，]+', "_", text).strip("_")
    return text[:limit] or "item"


def _export(item, path, width):
    exporter = pg.exporters.ImageExporter(item)
    exporter.parameters()["width"] = int(width)
    exporter.export(str(path))
    return path


def save_training_images(window, run_dir):
    """返回保存的文件路径列表。"""
    run_dir = Path(run_dir)
    from datetime import datetime
    out = run_dir / paths.REPORTS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    final=out
    out=out.with_name(".pending-"+out.name)
    out.mkdir(parents=True)
    charts = window.training_charts
    plots = [
        ("训练过程_1_损失曲线", charts.p_loss, True),
        ("训练过程_2_批内损失与梯度", charts.p_batch, bool(charts._bx)),
        ("validation_errors" if charts._numeric_panel else "训练过程_3_类别召回率与准确率", charts.p_pr,
         charts._numeric_panel or charts._last_conf is not None),
        ("训练过程_4_整体指标曲线", charts.p_acc, True),
    ]
    plots = [(name, plot) for name, plot, ok in plots if ok]

    saved = []
    results = TrainingResults()
    progress = None
    try:
        results.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        results.resize(*RESULT_SIZE)
        results.show()
        _pump()
        items = results._items if results.set_run(run_dir) else []

        total = len(plots) + len(items)
        progress = QProgressDialog(T("正在保存训练结果…"), None, 0, total, window)
        progress.setWindowTitle(T("保存训练结果"))
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setValue(0)
        progress.show()
        _pump()
        done = 0

        def step(label):
            nonlocal done
            done += 1
            progress.setLabelText(T("正在保存训练结果…（{}/{}）{}", done, total, label))
            progress.setValue(done)
            _pump()

        for name, plot in plots:
            saved.append(_export(plot, out / f"{name}.png", PLOT_WIDTH))
            step(name)

        combo = results._combo
        for idx, item in enumerate(items):
            combo.blockSignals(True)
            combo.setCurrentIndex(idx)
            combo.blockSignals(False)
            results._on_select(idx)
            _pump()
            path = out / f"训练结果_{idx + 1:02d}_{_slug(item['title'])}.png"
            saved.append(_export(results._glw.scene(), path, RESULT_WIDTH))
            step(item["title"])
    finally:
        if progress is not None:
            progress.close()
        results.close()
        results.deleteLater()
    import json
    (out/"index.json").write_text(json.dumps([p.name for p in saved]),"utf8")
    out.rename(final)
    return [final/p.name for p in saved]