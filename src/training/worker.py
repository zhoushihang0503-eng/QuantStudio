"""训练后台线程：把 run_training 放进 QThread，避免冻结 UI。"""
import traceback

from PySide6.QtCore import QThread, Signal

from training.trainer import TrainingCancelled, run_training


class TrainingWorker(QThread):
    epoch_finished = Signal(int, dict)   # (epoch, 该轮指标)
    batch_progress = Signal(dict)        # 批内进度（已节流）
    finished_ok = Signal(dict)           # 训练摘要
    failed = Signal(str)                 # 错误消息（含取消）

    def __init__(self, plan, run_dir, parent=None):
        super().__init__(parent)
        self._plan = plan
        self._run_dir = run_dir
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            summary = run_training(
                self._plan,
                self._run_dir,
                progress_cb=lambda epoch, m: self.epoch_finished.emit(epoch, m),
                cancel_check=lambda: self._cancelled,
                batch_cb=lambda d: self.batch_progress.emit(d),
            )
            self.finished_ok.emit(summary)
        except TrainingCancelled:
            self.failed.emit("训练已取消（尚无完整训练轮次，没有结果可保存）")
        except Exception as exc:
            detail = traceback.format_exc().rstrip()
            self.failed.emit(f"{type(exc).__name__}: {exc}\n{detail}")