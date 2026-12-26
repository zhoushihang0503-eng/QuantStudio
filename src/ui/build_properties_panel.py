from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDockWidget,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

WORKFLOW_EMPTY_SUMMARY = "工作流：空"

def build_properties_panel(window):
    window.properties_dock = QDockWidget(
        window.tr("属性"),
        window,
    )
    window.properties_dock.setObjectName("properties")
    window.properties_dock.setFeatures(
        QDockWidget.DockWidgetFeature.NoDockWidgetFeatures
    )
    window.properties_dock.setMinimumWidth(260)

    window.properties_panel = QWidget()
    layout = QFormLayout(window.properties_panel)

    window.property_name = QLabel(
        window.tr("未选择模块")
    )
    window.property_name.setWordWrap(True)
    layout.addRow(
        window.tr("模块名称"),
        window.property_name,
    )

    window.param_input = QLineEdit()
    window.param_input.setPlaceholderText(
        window.tr("输入参数值，例如 0.5")
    )
    window.param_input.returnPressed.connect(
        window._save_current_param
    )
    layout.addRow(
        window.tr("参数值"),
        window.param_input,
    )

    window.workflow_summary = QLabel(
        window.tr(WORKFLOW_EMPTY_SUMMARY)
    )
    window.workflow_summary.setWordWrap(True)
    layout.addRow(
        window.tr("工作流"),
        window.workflow_summary,
    )

    window.summary_button = QPushButton(
        window.tr("刷新工作流摘要")
    )
    window.summary_button.clicked.connect(
        window._update_workflow_summary
    )
    layout.addRow(window.summary_button)

    window.clear_button = QPushButton(
        window.tr("清空工作流")
    )
    window.clear_button.clicked.connect(
        window._clear_workflow
    )
    layout.addRow(window.clear_button)

    window.results_train_button = window.train_button
    window.train_button = QPushButton(
        window.tr("开始训练")
    )
    window.train_button.clicked.connect(
        window._start_training
    )
    layout.addRow(window.train_button)

    window.properties_dock.setWidget(
        window.properties_panel
    )
    window.addDockWidget(
        Qt.DockWidgetArea.RightDockWidgetArea,
        window.properties_dock,
    )