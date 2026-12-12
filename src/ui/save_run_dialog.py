"""训练结束后的"保存位置"对话框，以及把运行目录移动到所选位置。"""
import shutil
from pathlib import Path

from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QVBoxLayout,
)

from core import paths
from i18n.translate import T


def choose_directory(parent, start=""):
    """选择文件夹。使用 Qt 自带对话框，工具栏带"新建文件夹"按钮；取消返回 None。"""
    start = start if start and Path(start).expanduser().is_dir() else str(paths.get_runs_root())
    dialog = QFileDialog(parent, parent.tr("选择保存目录"), start)
    dialog.setFileMode(QFileDialog.FileMode.Directory)
    dialog.setOption(QFileDialog.Option.ShowDirsOnly, True)
    dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
    if dialog.exec() == QDialog.DialogCode.Accepted:
        files = dialog.selectedFiles()
        return files[0] if files else None
    return None


class SaveRunDialog(QDialog):
    def __init__(self, parent, run_dir, default_dir):
        super().__init__(parent)
        self._run_name = Path(run_dir).name
        self.setWindowTitle(self.tr("保存训练结果"))
        self.setMinimumWidth(640)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel(self.tr("训练已结束。运行目录将保存到下面的文件夹中（可直接修改路径）：")))

        row = QHBoxLayout()
        self.path_input = QLineEdit(str(default_dir))
        self.browse_button = QPushButton(self.tr("浏览…"))
        row.addWidget(self.path_input, 1)
        row.addWidget(self.browse_button)
        layout.addLayout(row)

        self.preview = QLabel()
        self.preview.setWordWrap(True)
        layout.addWidget(self.preview)

        buttons = QDialogButtonBox()
        buttons.addButton(self.tr("保存"), QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton(self.tr("保留在默认位置"), QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.path_input.textChanged.connect(self._update_preview)
        self.browse_button.clicked.connect(self._browse)
        self._update_preview()

    def chosen_dir(self):
        return self.path_input.text().strip()

    def _update_preview(self):
        base = self.chosen_dir()
        text = str(Path(base) / self._run_name) if base else self.tr("（未指定）")
        self.preview.setText(self.tr("完整目录：") + text)

    def _browse(self):
        path = choose_directory(self, self.chosen_dir())
        if path:
            self.path_input.setText(path)


def ask_and_move_run(window, run_dir, default_dir):
    """弹窗确认保存位置并移动运行目录；返回 (运行目录, 说明)。取消或失败保持原位。"""
    run_dir = Path(run_dir)
    dialog = SaveRunDialog(window, run_dir, default_dir)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return run_dir, "运行目录保留在默认位置：" + str(run_dir)
    text = dialog.chosen_dir()
    if not text:
        return run_dir, "未指定目录，运行目录保留在默认位置：" + str(run_dir)
    root = Path(text).expanduser()
    try:
        root.mkdir(parents=True, exist_ok=True)
        if root.resolve() == run_dir.parent.resolve():
            return run_dir, "运行目录已在所选位置：" + str(run_dir)
        target = root / run_dir.name
        index = 1
        while target.exists():
            index += 1
            target = root / f"{run_dir.name}_{index}"
        shutil.move(str(run_dir), str(target))
    except OSError as exc:
        return run_dir, f"移动失败，运行目录保留在默认位置（{exc}）：{run_dir}"
    paths.register_runs_root(root)
    return target, T("运行目录已保存到：{}", str(target))