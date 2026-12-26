def retranslate_input_definition_page(window):
    if not hasattr(window, "input_group"):
        return

    window.input_group.setTitle(window.tr("输入参数"))

    window.input_columns_label.setText(window.tr("输入参数"))
    window.input_columns_input.setPlaceholderText(
        window.tr("输入参数列名，使用英文逗号分隔")
    )

    window.label_group.setTitle(window.tr("标签"))

    window.label_column_label.setText(window.tr("标签列"))
    window.label_column_input.setPlaceholderText(window.tr("标签列名"))

    window.task_type_row_label.setText(window.tr("任务类型"))
    window.task_type_label.setText(window.tr("任务类型：尚未选择"))