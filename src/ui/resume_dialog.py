"""继续训练对话框：选择一次已有运行，设置权重来源、追加轮数和学习率。

继续训练沿用所选运行保存的画布（workflow）、数据设置和训练参数（plan.json），
只改动：学习率（可改）、追加的轮数、权重来源。当前画布与页面控件不受影响。
为保证测试集不被"见过"，训练参数里应设置随机种子（划分可复现）。
"""
import copy
import json
from pathlib import Path

from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QLabel, QMessageBox, QSpinBox, QVBoxLayout,
)

from core.paths import get_known_roots, get_runs_root

LAST_FILE = "model_last.pt"
BEST_FILE = "model_best.pt"


# ---------- 纯逻辑（不依赖界面） ----------
def _checkpoint_epoch(path):
    try:
        import torch
        state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and state.get("epoch") is not None:
            return int(state["epoch"])
    except Exception:
        pass
    return None


def inspect_run(run_dir):
    """检查一个运行目录能否继续训练；返回信息字典，不满足条件抛 ValueError。"""
    run_dir = Path(run_dir)
    plan_path = run_dir / "plan.json"
    if not plan_path.is_file():
        raise ValueError("该目录里没有 plan.json，不是有效的运行目录")
    try:
        from training.artifacts import load_run_plan
        plan = load_run_plan(run_dir)
    except Exception as exc:
        raise ValueError(f"plan.json 读取失败：{exc}")
    for key in ("workflow", "data_source", "training"):
        if key not in plan:
            raise ValueError(f"plan.json 缺少 {key} 部分")

    has_last = (run_dir / LAST_FILE).is_file()
    has_best = (run_dir / BEST_FILE).is_file()
    if not (has_last or has_best):
        raise ValueError("该运行没有保存权重（model_last.pt / model_best.pt）")

    metrics = {}
    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}
    metric_epochs = [e.get("epoch", 0) for e in metrics.get("epochs", [])]
    metrics_last = max(metric_epochs) if metric_epochs else None

    last_epoch = (_checkpoint_epoch(run_dir / LAST_FILE) if has_last else None) \
        or metrics_last
    best_epoch = metrics.get("best_epoch") or last_epoch
    return {"plan": plan, "has_last": has_last, "has_best": has_best,
            "last_epoch": last_epoch, "best_epoch": best_epoch,
            "metrics": metrics}


def build_resume_plan(plan, run_dir, checkpoint, start_epoch, extra_epochs,
                      learning_rate=None, load_optimizer=True):
    """由旧运行的 plan 生成续训计划（深拷贝，不改原对象）。"""
    new_plan = copy.deepcopy(plan)
    training = new_plan["training"]
    if learning_rate is not None and "learning_rate" in training:
        training["learning_rate"] = learning_rate
    training["epochs"] = int(start_epoch) + int(extra_epochs)
    new_plan["name"] = "resume"
    new_plan["resume"] = {
        "enabled": True,
        "run_dir": str(run_dir),
        "checkpoint": checkpoint,
        "extra_epochs": int(extra_epochs),
        "start_epoch": int(start_epoch),
        "load_optimizer": bool(load_optimizer) and checkpoint == LAST_FILE,
    }
    return new_plan


def _training_summary(plan):
    training = plan.get("training", {})
    parts = []
    for key, label in (("optimizer", "优化器"), ("learning_rate", "学习率"),
                       ("batch_size", "批大小"), ("seed", "随机种子"),
                       ("epochs", "原计划 epochs")):
        if training.get(key) is not None:
            parts.append(f"{label} {training[key]}")
    return "，".join(parts) if parts else "（无）"


# ---------- 对话框 ----------
class ResumeDialog(QDialog):
    def __init__(self, run_dir, info, parent=None):
        super().__init__(parent)
        self.setWindowTitle("继续训练")
        self._run_dir = Path(run_dir)
        self._info = info
        plan = info["plan"]
        training = plan.get("training", {})

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

        form.addRow("来源运行：", QLabel(str(self._run_dir)))
        done = info["last_epoch"]
        form.addRow("已完成：", QLabel(
            (f"{done} 轮" if done else "未知")
            + (f"（最佳轮次 {info['best_epoch']}）" if info["best_epoch"] else "")))
        form.addRow("沿用的训练参数：", QLabel(_training_summary(plan)))

        self._source = QComboBox()
        self._source.addItem("最近一轮（model_last.pt，含优化器状态）", LAST_FILE)
        self._source.addItem("最佳权重（model_best.pt，仅权重）", BEST_FILE)
        model = self._source.model()
        if not info["has_last"]:
            model.item(0).setEnabled(False)
        if not info["has_best"]:
            model.item(1).setEnabled(False)
        self._source.setCurrentIndex(0 if info["has_last"] else 1)
        self._source.currentIndexChanged.connect(self._sync_optimizer_box)
        form.addRow("权重来源：", self._source)

        self._optimizer_box = QCheckBox("沿用优化器状态（动量 / Adam 统计）")
        self._optimizer_box.setChecked(True)
        form.addRow("", self._optimizer_box)

        self._extra = QSpinBox()
        self._extra.setRange(1, 100000)
        original = training.get("epochs")
        self._extra.setValue(int(original) if isinstance(original, int)
                             and original > 0 else 5)
        form.addRow("追加轮数：", self._extra)

        self._lr = QDoubleSpinBox()
        self._lr.setDecimals(8)
        self._lr.setRange(1e-8, 100.0)
        self._lr.setSingleStep(1e-4)
        lr = training.get("learning_rate")
        self._lr.setValue(float(lr) if isinstance(lr, (int, float)) and lr > 0
                          else 0.001)
        self._lr_enabled = "learning_rate" in training
        self._lr.setEnabled(self._lr_enabled)
        form.addRow("学习率：", self._lr)

        if training.get("seed") is None:
            warn = QLabel("注意：训练参数里没有随机种子，数据划分会与上次不同，"
                          "测试集可能混入已训练过的样本。")
            warn.setWordWrap(True)
            warn.setStyleSheet("color: #B03A2E;")
            layout.addWidget(warn)
        hint = QLabel("将使用该运行保存的画布、数据设置与训练参数；"
                      "学习率调度会从本次重新计数。当前画布不受影响。")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("开始继续训练")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._sync_optimizer_box()

    def _sync_optimizer_box(self):
        is_last = self._source.currentData() == LAST_FILE
        self._optimizer_box.setEnabled(is_last)

    def result_options(self):
        checkpoint = self._source.currentData()
        if checkpoint == LAST_FILE:
            start_epoch = self._info["last_epoch"] or 0
        else:
            start_epoch = self._info["best_epoch"] or self._info["last_epoch"] or 0
        lr = self._lr.value() if self._lr_enabled else None
        plan = build_resume_plan(
            self._info["plan"], self._run_dir, checkpoint, start_epoch,
            self._extra.value(), lr, self._optimizer_box.isChecked())
        note = [
            f"继续训练：来源 {self._run_dir}",
            f"  权重文件 {checkpoint}（已训练到第 {start_epoch} 轮），"
            f"追加 {self._extra.value()} 轮 → 到第 {start_epoch + self._extra.value()} 轮",
            f"  沿用训练参数：{_training_summary(self._info['plan'])}"
            + (f"；本次学习率 {lr:g}" if lr is not None else ""),
        ]
        return {"plan": plan, "note": note, "parent_run_dir": str(self._run_dir)}


def ask_resume_options(window):
    """让用户选择运行目录并设置续训选项；取消时返回 None。"""
    chosen = QFileDialog.getExistingDirectory(
        window, "选择要继续训练的运行目录", _start_dir())
    if not chosen:
        return None
    try:
        info = inspect_run(chosen)
    except ValueError as exc:
        QMessageBox.warning(window, "无法继续训练", str(exc))
        return None
    dialog = ResumeDialog(chosen, info, window)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    return dialog.result_options()

def _start_dir():
    roots = get_known_roots()
    return str(roots[0]) if roots else str(get_runs_root())