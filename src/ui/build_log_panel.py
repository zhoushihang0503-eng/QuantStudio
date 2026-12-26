from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDockWidget,
    QPlainTextEdit,
)

STARTUP_LOG_MESSAGE = "主窗口启动完成。"

def build_log_panel(window):
    window.log_view = QPlainTextEdit()
    window.log_view.setReadOnly(True)
    window.log_view.setMaximumBlockCount(1000)
    window.log_view.appendPlainText(
        window.tr(STARTUP_LOG_MESSAGE)
    )

    window.log_dock = QDockWidget(
        window.tr("运行日志"),
        window,
    )
    window.log_dock.setObjectName("run_log")
    window.log_dock.setFeatures(
        QDockWidget.DockWidgetFeature.NoDockWidgetFeatures
    )
    window.log_dock.setMinimumHeight(180)
    window.log_dock.setWidget(window.log_view)

    window.addDockWidget(
        Qt.DockWidgetArea.BottomDockWidgetArea,
        window.log_dock,
    )

def retranslate_log_panel(window):
    if not hasattr(window, "log_view"):
        return

    document = window.log_view.document()

    if document.blockCount() == 0:
        return

    first_block = document.firstBlock()

    cursor = window.log_view.textCursor()
    cursor.setPosition(first_block.position())
    cursor.movePosition(
        cursor.MoveOperation.EndOfBlock,
        cursor.MoveMode.KeepAnchor,
    )
    cursor.insertText(
        window.tr(STARTUP_LOG_MESSAGE)
    )