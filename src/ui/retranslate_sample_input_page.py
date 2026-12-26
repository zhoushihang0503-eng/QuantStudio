def retranslate_sample_input_page(window):
    if not hasattr(window, "data_group"):
        return

    window.data_group.setTitle(window.tr("样本输入"))

    window.data_file_label.setText(window.tr("数据文件"))
    window.data_file_input.setPlaceholderText(
        window.tr("选择或输入数据文件路径")
    )

    window.split_group.setTitle(window.tr("数据集划分"))

    window.train_ratio_label.setText(window.tr("训练集比例"))
    window.train_ratio_input.setPlaceholderText(window.tr("例如：0.7"))

    window.validation_ratio_label.setText(window.tr("验证集比例"))
    window.validation_ratio_input.setPlaceholderText(window.tr("例如：0.15"))

    window.test_ratio_label.setText(window.tr("测试集比例"))
    window.test_ratio_input.setPlaceholderText(window.tr("例如：0.15"))