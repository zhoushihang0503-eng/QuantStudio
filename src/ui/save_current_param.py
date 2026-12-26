from datetime import datetime


def save_current_param(window):
    current = window.workflow.get_last_module()

    if current is None:
        window.statusBar().showMessage("请先选择一个模块")
        return

    value = window.param_input.text().strip()

    if not value:
        window.statusBar().showMessage("参数值不能为空")
        return

    window.workflow.save_param(value)

    timestamp = datetime.now().strftime("%H:%M:%S")
    window.log_view.appendPlainText(
        f"[{timestamp}] 已保存参数：{current.name} = {value}"
    )
    window.statusBar().showMessage(
        f"已保存参数：{current.name} = {value}"
    )

    window.workflow_summary.setText(
        window.workflow.summary()
    )