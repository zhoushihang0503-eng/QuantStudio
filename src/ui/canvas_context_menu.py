from PySide6.QtWidgets import QDialog

from ui.module_selection_dialog import ModuleSelectionDialog



def insert_module_before(window, index):
    dialog = ModuleSelectionDialog(
        window,
        "在此模块前插入",
    )

    if dialog.exec() != QDialog.DialogCode.Accepted:
        return

    module_name = dialog.selected_module()

    if module_name is None:
        return

    window.workflow.insert_module(index, module_name)
    refresh_after_edit(window, module_name)


def insert_module_after(window, index):
    dialog = ModuleSelectionDialog(
        window,
        "在此模块后插入",
    )

    if dialog.exec() != QDialog.DialogCode.Accepted:
        return

    module_name = dialog.selected_module()

    if module_name is None:
        return

    window.workflow.insert_module(index + 1, module_name)
    refresh_after_edit(window, module_name)


def replace_module_at(window, index):
    dialog = ModuleSelectionDialog(
        window,
        "替换此模块",
    )

    if dialog.exec() != QDialog.DialogCode.Accepted:
        return

    module_name = dialog.selected_module()

    if module_name is None:
        return

    window.workflow.replace_module(index, module_name)
    refresh_after_edit(window, module_name)


def remove_module_at(window, index):
    if index < 0 or index >= len(window.workflow.modules):
        return

    removed_name = window.workflow.modules[index].name
    window.workflow.remove_module(index)

    refresh_after_edit(window, removed_name)


def refresh_after_edit(window, module_name):
    from ui.update_model_canvas import update_model_canvas

    update_model_canvas(window)

    window.property_name.setText(
        f"{module_name} | 工作流数量："
        f"{len(window.workflow.modules)}"
    )
    window.param_input.clear()
    window.statusBar().showMessage(
        f"工作流已更新：{module_name} | "
        "当前仅展示模块清单，未执行计算"
    )

    from datetime import datetime

    timestamp = datetime.now().strftime("%H:%M:%S")
    window.log_view.appendPlainText(
        f"[{timestamp}] 工作流已更新：{module_name}，"
        f"工作流数量：{len(window.workflow.modules)}"
    )