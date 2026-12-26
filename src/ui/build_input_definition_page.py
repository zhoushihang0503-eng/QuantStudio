from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QVBoxLayout,
)


def build_input_definition_page(window):
    layout = QVBoxLayout(window.input_definition_page)

    # ---- 自动完成 ----
    window.auto_group = QGroupBox(window.tr("输入与标签的确定方式"))
    auto_form = QFormLayout(window.auto_group)

    window.auto_complete_check = QCheckBox(
        window.tr("自动完成（使用载入数据的默认输入与标签）")
    )
    window.auto_complete_check.setChecked(True)
    auto_form.addRow(window.auto_complete_check)

    window.auto_status_label = QLabel(window.tr(""))
    auto_form.addRow(window.auto_status_label)

    layout.addWidget(window.auto_group)

    # ---- 手动选择：输入参数 ----
    window.input_group = QGroupBox(window.tr("输入参数"))
    input_form = QFormLayout(window.input_group)

    window.input_columns_label = QLabel(window.tr("输入参数"))
    window.input_columns_input = QLineEdit()
    window.input_columns_input.setPlaceholderText(
        window.tr("输入参数列名，使用英文逗号分隔")
    )
    input_form.addRow(window.input_columns_label, window.input_columns_input)

    layout.addWidget(window.input_group)

    # ---- 手动选择：标签 ----
    window.label_group = QGroupBox(window.tr("标签"))
    label_form = QFormLayout(window.label_group)

    window.label_column_label = QLabel(window.tr("标签列"))
    window.label_column_input = QLineEdit()
    window.label_column_input.setPlaceholderText(window.tr("标签列名"))
    label_form.addRow(window.label_column_label, window.label_column_input)

    window.task_type_row_label = QLabel(window.tr("任务类型"))
    window.task_type_label = QLabel(window.tr("任务类型：尚未选择"))
    label_form.addRow(window.task_type_row_label, window.task_type_label)

    layout.addWidget(window.label_group)

    layout.addStretch()

    # ---- 信号连接 ----
    window.auto_complete_check.toggled.connect(
        lambda checked: _update_manual_enabled(window, checked)
    )

    _update_manual_enabled(window, window.auto_complete_check.isChecked())


def _update_manual_enabled(window, auto_checked):
    """勾选自动完成时，手动选择区变灰；取消后可手动选择。"""
    manual_enabled = not auto_checked
    window.input_group.setEnabled(manual_enabled)
    window.label_group.setEnabled(manual_enabled)


def collect_input_definition_params(window):
    """收集输入定义页参数，供 compile 使用。"""
    auto = window.auto_complete_check.isChecked()
    return {
        "auto_complete": auto,
        "input_columns": (
            None if auto
            else [c.strip() for c in window.input_columns_input.text().split(",") if c.strip()]
        ),
        "label_column": (
            None if auto
            else window.label_column_input.text().strip()
        ),
    }