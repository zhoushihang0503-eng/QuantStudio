from PySide6.QtWidgets import QMainWindow


from core.workflow import Workflow
from core.get_allowed_next_modules import get_allowed_next_modules


from ui.build_workflow_tabs import build_workflow_tabs
from ui.build_sample_input_page import build_sample_input_page
from ui.build_module_library import build_module_library
from ui.build_training_result_page import build_training_result_page
from ui.build_input_definition_page import build_input_definition_page
from ui.build_training_params_page import build_training_params_page
from ui.build_model_design_page import build_model_design_page
from ui.build_properties_panel import build_properties_panel
from ui.build_log_panel import build_log_panel
from ui.on_module_item_clicked import on_module_item_clicked
from ui.on_module_selected import on_module_selected
from ui.save_current_param import save_current_param
from ui.update_workflow_summary import update_workflow_summary
from ui.clear_workflow import clear_workflow
from ui.start_training import start_training
from ui.update_module_item_states import update_module_item_states


from i18n.language_manager import LanguageManager
from ui.build_language_toolbar import build_language_toolbar
from ui.on_language_changed import on_language_changed
from ui.retranslate_main_window import retranslate_main_window
from ui.build_project_menu import build_project_menu
from ui.close_guard import guard_close_event


DEFAULT_LANGUAGE = "en"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.language_manager = LanguageManager()

        self.setWindowTitle(
            self.tr("QuantStudio | 主窗口骨架")
        )

        self.workflow = Workflow()
        self.resize(1200, 800)

        self._build_language_toolbar()
        self._build_workflow_tabs()
        self._build_sample_input_page()
        self._build_training_result_page()
        self._build_input_definition_page()
        self._build_model_design_page()
        self._build_training_params_page()
        self._build_properties_panel()
        self._build_module_library()
        self._build_log_panel()

        self.statusBar().showMessage(
            self.tr("就绪 | 工作流环节已建立")
        )

        build_project_menu(self)

        from ui.studio import Studio
        self.studio = Studio(self)
        self._apply_default_language("en")

    def _apply_default_language(self, language):
        """窗口显示前一次性套用默认语言：先把下拉框设为该语言（不触发切换信号），
        再装载翻译器并统一重译，用户看到的第一帧就是该语言。"""
        selector = self.language_selector
        index = selector.findData(language)
        if index < 0:
            return
        selector.blockSignals(True)
        selector.setCurrentIndex(index)
        selector.blockSignals(False)
        self.language_manager.apply_language(language)
        self.retranslateUi()

    def _build_workflow_tabs(self):
        build_workflow_tabs(self)

    def _build_sample_input_page(self):
        build_sample_input_page(self)

    def _build_training_result_page(self):
        build_training_result_page(self)

    def _build_input_definition_page(self):
        build_input_definition_page(self)

    def _build_training_params_page(self):
        build_training_params_page(self)

    def _on_module_item_clicked(self, item, column):
        on_module_item_clicked(self, item, column)

    def _build_model_design_page(self):
        build_model_design_page(self)

    def _build_module_library(self):
        build_module_library(self)

    def _build_properties_panel(self):
        build_properties_panel(self)

    def _on_module_selected(self, name):
        on_module_selected(self, name)

    def _build_log_panel(self):
        build_log_panel(self)

    def _save_current_param(self):
        save_current_param(self)

    def _update_workflow_summary(self):
        update_workflow_summary(self)

    def _clear_workflow(self):
        clear_workflow(self)

    def _start_training(self):
        start_training(self)

    def _get_allowed_next_modules(self):
        return get_allowed_next_modules(self)

    def _update_module_item_states(self):
        update_module_item_states(self)

    def _build_language_toolbar(self):
        build_language_toolbar(self)

    def _on_language_changed(self, index):
        on_language_changed(self, index)

    def retranslateUi(self):
        retranslate_main_window(self)
        if hasattr(self,"studio"): self.studio.translate()

    def closeEvent(self, event):
        guard_close_event(self, event)