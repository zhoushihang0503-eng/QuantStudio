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
            import torch, numpy as np
            np.finfo(np.float32)
            np.finfo(np.float64)
            from training.artifacts import append_log
            if self._plan.get('flush_denormal'):
                enabled=torch.set_flush_denormal(True)
                append_log(self._run_dir,f'CPU flush_denormal enabled={enabled}')
            summary = run_training(
                self._plan,
                self._run_dir,
                progress_cb=lambda epoch, m: self.epoch_finished.emit(epoch, m),
                cancel_check=lambda: self._cancelled,
                batch_cb=self.batch_progress.emit if self._plan.get("live_batches",True) else lambda d:None,
            )
            self.finished_ok.emit(summary)
        except TrainingCancelled:
            self.failed.emit("cancelled")
        except Exception as exc:
            detail=""
            self.failed.emit(f"{type(exc).__name__}: {exc}\n{detail}")