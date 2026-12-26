from ui.auto_retranslate import retranslate_all
from ui.retranslate_input_definition_page import (
    retranslate_input_definition_page,
)
from ui.retranslate_model_design_page import (
    retranslate_model_design_page,
)
from ui.retranslate_log_panel import (
    retranslate_log_panel,
)
from ui.retranslate_properties_panel import (
    retranslate_properties_panel,
)


def retranslate_main_window(window):
    window.setWindowTitle(
        window.tr("QuantStudio | 主窗口骨架")
    )


    window.language_label.setText(window.tr("语言："))


    window.language_selector.setItemText(0, window.tr("中文"))
    window.language_selector.setItemText(1, window.tr("EN"))


    window.statusBar().showMessage(
        window.tr("就绪 | 工作流环节已建立")
    )


    window._retranslate_workflow_tabs()
    retranslate_all(window)
    retranslate_input_definition_page(window)
    retranslate_log_panel(window)
    retranslate_properties_panel(window)
    retranslate_model_design_page(window)