import multiprocessing
import os
import sys
from pathlib import Path


def _setup_frozen_logging():
    """打包后（无控制台）把 stdout/stderr 和崩溃信息写入日志文件。"""
    if not getattr(sys, "frozen", False):
        return
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home())
    log_dir = base / "QuantStudioV2" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stream = open(log_dir / "quantstudio.log", "a", encoding="utf-8", buffering=1)
    sys.stdout = stream
    sys.stderr = stream
    import faulthandler
    faulthandler.enable(stream)


_setup_frozen_logging()

from PySide6.QtWidgets import QApplication  # noqa: E402

from ui.main_window import MainWindow  # noqa: E402


def main() -> int:
    app = QApplication(sys.argv)
    from core.version import VERSION
    app.setApplicationVersion(VERSION)
    app.setApplicationName("QuantStudio")
    app.setOrganizationName("QuantStudio")
    app.setStyle("Fusion")

    if "--selftest" in sys.argv:
        from core.offline_check import verify
        verify()
        return 0
    window = MainWindow()
    window.show()
    if "--smoke" in sys.argv:
        from core.model_builder import build_model
        window.studio.apply_template()
        app.processEvents()
        net,_=build_model(window.workflow)
        assert sum(p.numel() for p in net.parameters())==31530
        return 0

    return app.exec()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())