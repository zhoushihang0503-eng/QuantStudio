from ui.build_properties_panel import (
    WORKFLOW_EMPTY_SUMMARY,
)


WORKFLOW_EMPTY_SUMMARY_EN = "Workflow: Empty"

def retranslate_properties_panel(window):
    window.properties_dock.setWindowTitle(
        window.tr("属性")
    )

    layout = window.properties_panel.layout()

    layout.labelForField(
        window.property_name
    ).setText(
        window.tr("模块名称")
    )

    window.property_name.setText(
        window.tr("未选择模块")
    )

    window.param_input.setPlaceholderText(
        window.tr("输入参数值，例如 0.5")
    )

    layout.labelForField(
        window.param_input
    ).setText(
        window.tr("参数值")
    )

    layout.labelForField(
        window.workflow_summary
    ).setText(
        window.tr("工作流")
    )

    """
    print(
        "DEBUG summary text:",
        repr(window.workflow_summary.text()),
    )
    """

    if window.workflow_summary.text() in (
        WORKFLOW_EMPTY_SUMMARY,
        WORKFLOW_EMPTY_SUMMARY_EN,
    ):
        window.workflow_summary.setText(
            window.tr(WORKFLOW_EMPTY_SUMMARY)
        )

    window.summary_button.setText(
        window.tr("刷新工作流摘要")
    )

    window.clear_button.setText(
        window.tr("清空工作流")
    )

    window.train_button.setText(
        window.tr("开始训练")
    )