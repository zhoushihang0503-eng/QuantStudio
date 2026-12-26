from ui.build_log_panel import (
    STARTUP_LOG_MESSAGE,
)

def retranslate_log_panel(window):
    window.log_dock.setWindowTitle(
        window.tr("运行日志")
    )

    if window.log_view.toPlainText() == STARTUP_LOG_MESSAGE:
        window.log_view.setPlainText(
            window.tr(STARTUP_LOG_MESSAGE)
        )