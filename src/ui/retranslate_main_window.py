from ui.auto_retranslate import retranslate_all
from ui.build_training_charts import TrainingCharts
from ui.build_training_results import TrainingResults
from ui.retranslate_model_design_page import (
    retranslate_model_design_page,
)
from ui.retranslate_log_panel import (
    retranslate_log_panel,
)
from ui.retranslate_properties_panel import (
    retranslate_properties_panel,
)

from ui.build_inference_page import retranslate_inference_page
from ui.build_project_menu import retranslate_project_menu


def retranslate_main_window(window):
    window.setWindowTitle(
        window.tr("QuantStudio | 主窗口骨架")
    )

    window.statusBar().showMessage(
        window.tr("就绪 | 工作流环节已建立")
    )


    retranslate_all(window)
    retranslate_project_menu(window)
    retranslate_log_panel(window)
    retranslate_properties_panel(window)
    retranslate_model_design_page(window)

    for charts in window.findChildren(TrainingCharts):
        charts.retranslate()

    for results in window.findChildren(TrainingResults):
        results.retranslate()