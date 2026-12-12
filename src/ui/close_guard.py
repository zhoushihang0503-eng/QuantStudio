"""主窗口关闭保护：训练进行中时弹窗确认，避免线程被直接销毁。

用法：在主窗口类里重写 closeEvent，一行调用本模块的 guard_close_event：

    def closeEvent(self, event):
        guard_close_event(self, event)

训练没在跑时直接放行；训练在跑时弹窗三选一：
- 中止并保存后退出：走 ui.start_training.stop_training 的正常中止流程，
  当前 batch 结束后保存已完成轮次的全部结果（含 confusion.json），再关窗口；
- 直接退出：不通知线程，磁盘上保留每轮原子写入的检查点（丢当轮进度）；
- 取消：留在 app。
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox


def guard_close_event(window, event):
    """window 需有 training_worker 属性（TrainingWorker/QThread）。"""
    inference_worker = getattr(window, "inference_worker", None)
    if inference_worker is not None and inference_worker.isRunning():
        inference_worker.wait()
        
    worker = getattr(window, "training_worker", None)
    if worker is None or not worker.isRunning():
        event.accept()
        return

    box = QMessageBox(window)
    box.setWindowTitle("训练正在进行")
    box.setIcon(QMessageBox.Icon.Warning)
    box.setText("训练正在进行，关闭前要如何处理？")
    abort_button = box.addButton("中止并保存后退出",
                                 QMessageBox.ButtonRole.AcceptRole)
    force_button = box.addButton("直接退出（保留已保存的断点）",
                                 QMessageBox.ButtonRole.DestructiveRole)
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.exec()

    clicked = box.clickedButton()
    if clicked is not abort_button and clicked is not force_button:
        event.ignore()
        return

    if clicked is abort_button:
        from ui.start_training import stop_training
        stop_training(window)

    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        worker.wait()
    finally:
        QApplication.restoreOverrideCursor()
    event.accept()