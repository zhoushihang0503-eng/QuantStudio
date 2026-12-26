from datetime import datetime


from ui.update_model_canvas import update_model_canvas



def clear_workflow(window):
    window.workflow.clear()
    update_model_canvas(window)

    window.workflow_summary.setText("工作流：空")
    window.property_name.setText("未选择模块")
    window.param_input.clear()
    window.statusBar().showMessage("已清空工作流")

    timestamp = datetime.now().strftime("%H:%M:%S")
    window.log_view.appendPlainText(
        f"[{timestamp}] 已清空工作流"
    )