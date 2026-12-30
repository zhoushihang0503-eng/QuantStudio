from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)


def _make_path_row(line_edit, browse_button):
    row = QHBoxLayout()
    row.addWidget(line_edit)
    row.addWidget(browse_button)
    return row


def build_sample_input_page(window):
    layout = QVBoxLayout(window.sample_input_page)

    # 多选文件的存储位置（声明，不读取内容）
    window.data_files = []          # CSV
    window.numpy_x_files = []       # NumPy：X 文件列表
    window.numpy_y_files = []       # NumPy：y 文件列表
    window.parquet_files = []       # Parquet

    # ---- 数据源选择 ----
    window.source_group = QGroupBox(window.tr("数据源"))
    source_form = QFormLayout(window.source_group)

    window.source_label = QLabel(window.tr("数据来源"))
    window.source_combo = QComboBox()
    window.source_combo.addItems([
        window.tr("CSV 文件（本地）"),
        window.tr("NumPy 数组（本地）"),
        window.tr("内置数据集（下载）"),
        window.tr("Parquet 文件（本地）"),
    ])
    source_form.addRow(window.source_label, window.source_combo)

    layout.addWidget(window.source_group)

    # ---- 路径一：CSV 文件 ----
    window.data_group = QGroupBox(window.tr("样本输入"))
    data_form = QFormLayout(window.data_group)

    window.data_file_label = QLabel(window.tr("数据文件"))
    window.data_file_input = QLineEdit()
    window.data_file_input.setReadOnly(True)
    window.data_file_input.setPlaceholderText(
        window.tr("选择数据文件（可多选，按顺序拼接）")
    )
    window.data_file_button = QPushButton(window.tr("浏览…"))
    data_form.addRow(
        window.data_file_label,
        _make_path_row(window.data_file_input, window.data_file_button),
    )

    layout.addWidget(window.data_group)

    # ---- 路径二：NumPy 数组（本地）----
    window.numpy_group = QGroupBox(window.tr("NumPy 数组"))
    numpy_form = QFormLayout(window.numpy_group)

    window.numpy_x_label = QLabel(
        window.tr("数据文件（X，可多选；或单个同时含 X 和 y 的 .npz）")
    )
    window.numpy_x_input = QLineEdit()
    window.numpy_x_input.setReadOnly(True)
    window.numpy_x_input.setPlaceholderText(
        window.tr("选择 .npy / .npz 文件（可多选，按顺序拼接）")
    )
    window.numpy_x_button = QPushButton(window.tr("浏览…"))
    numpy_form.addRow(
        window.numpy_x_label,
        _make_path_row(window.numpy_x_input, window.numpy_x_button),
    )

    window.numpy_x_key_label = QLabel(window.tr("X 的键名"))
    window.numpy_x_key_input = QLineEdit()
    window.numpy_x_key_input.setPlaceholderText(
        window.tr("留空则自动匹配，例如：x_train")
    )
    numpy_form.addRow(window.numpy_x_key_label, window.numpy_x_key_input)

    window.numpy_y_label = QLabel(window.tr("y 文件（标签，可选，可多选）"))
    window.numpy_y_input = QLineEdit()
    window.numpy_y_input.setReadOnly(True)
    window.numpy_y_input.setPlaceholderText(
        window.tr("留空表示标签在同一个 .npz 文件里")
    )
    window.numpy_y_button = QPushButton(window.tr("浏览…"))
    numpy_form.addRow(
        window.numpy_y_label,
        _make_path_row(window.numpy_y_input, window.numpy_y_button),
    )

    window.numpy_y_key_label = QLabel(window.tr("y 的键名"))
    window.numpy_y_key_input = QLineEdit()
    window.numpy_y_key_input.setPlaceholderText(
        window.tr("留空则自动匹配，例如：y_train")
    )
    numpy_form.addRow(window.numpy_y_key_label, window.numpy_y_key_input)

    window.numpy_normalize_label = QLabel(window.tr("归一化"))
    window.numpy_normalize_combo = QComboBox()
    window.numpy_normalize_combo.addItems([
        window.tr("除以 255"),
        window.tr("无"),
    ])
    numpy_form.addRow(window.numpy_normalize_label, window.numpy_normalize_combo)

    window.numpy_channel_label = QLabel(window.tr("补通道维"))
    window.numpy_channel_check = QCheckBox(
        window.tr("X 为 (N, H, W) 时自动补成 (N, 1, H, W)")
    )
    window.numpy_channel_check.setChecked(True)
    numpy_form.addRow(window.numpy_channel_label, window.numpy_channel_check)

    window.numpy_label_tf_label = QLabel(window.tr("标签转换"))
    window.numpy_label_tf_combo = QComboBox()
    window.numpy_label_tf_combo.addItems([
        window.tr("原样使用"),
        window.tr("多热转二分类"),
        window.tr("取 argmax"),
    ])
    numpy_form.addRow(window.numpy_label_tf_label, window.numpy_label_tf_combo)

    layout.addWidget(window.numpy_group)

    # ---- 路径三：内置数据集（下载）----
    window.builtin_group = QGroupBox(window.tr("内置数据集"))
    builtin_form = QFormLayout(window.builtin_group)

    window.builtin_dataset_label = QLabel(window.tr("数据集"))
    window.builtin_dataset_combo = QComboBox()
    from training.data.vision import DATASETS
    window.builtin_dataset_combo.addItems(list(DATASETS))
    builtin_form.addRow(window.builtin_dataset_label, window.builtin_dataset_combo)

    window.builtin_format_label = QLabel(window.tr("输入格式"))
    window.builtin_format_combo = QComboBox()
    window.builtin_format_combo.addItems([
        window.tr("image (C, H, W)"),
        window.tr("feature_vector (F,)"),
    ])
    builtin_form.addRow(window.builtin_format_label, window.builtin_format_combo)

    layout.addWidget(window.builtin_group)

    # ---- 路径四：Parquet 文件（本地）----
    window.parquet_group = QGroupBox(window.tr("Parquet 文件"))
    parquet_form = QFormLayout(window.parquet_group)

    window.parquet_file_label = QLabel(window.tr("数据文件"))
    window.parquet_file_input = QLineEdit()
    window.parquet_file_input.setReadOnly(True)
    window.parquet_file_input.setPlaceholderText(
        window.tr("选择 Parquet 文件（可多选，按顺序拼接）")
    )
    window.parquet_file_button = QPushButton(window.tr("浏览…"))
    parquet_form.addRow(
        window.parquet_file_label,
        _make_path_row(window.parquet_file_input, window.parquet_file_button),
    )

    layout.addWidget(window.parquet_group)

    # ---- 划分设置（四种数据源共用）----
    window.split_group = QGroupBox(window.tr("数据集划分"))
    split_form = QFormLayout(window.split_group)

    window.split_mode_label = QLabel(window.tr("划分方式"))
    window.split_mode_combo = QComboBox()
    window.split_mode_combo.addItems([
        window.tr("按比例（随机）"),
        window.tr("按时序（顺序）"),
    ])
    split_form.addRow(window.split_mode_label, window.split_mode_combo)

    window.split_train_label = QLabel(window.tr("训练比例 (%)"))
    window.split_train_spin = QSpinBox()
    window.split_train_spin.setRange(0, 100)
    window.split_train_spin.setValue(70)
    split_form.addRow(window.split_train_label, window.split_train_spin)

    window.split_val_label = QLabel(window.tr("验证比例 (%)"))
    window.split_val_spin = QSpinBox()
    window.split_val_spin.setRange(0, 100)
    window.split_val_spin.setValue(15)
    split_form.addRow(window.split_val_label, window.split_val_spin)

    window.split_test_label = QLabel(window.tr("测试比例 (%)"))
    window.split_test_spin = QSpinBox()
    window.split_test_spin.setRange(0, 100)
    window.split_test_spin.setValue(15)
    split_form.addRow(window.split_test_label, window.split_test_spin)

    window.split_stratify_label = QLabel(window.tr("分层抽样"))
    window.split_stratify_check = QCheckBox(window.tr("按类别比例划分"))
    window.split_stratify_check.setChecked(True)
    split_form.addRow(window.split_stratify_label, window.split_stratify_check)

    window.split_seed_label = QLabel(window.tr("随机种子"))
    window.split_seed_spin = QSpinBox()
    window.split_seed_spin.setRange(0, 999999)
    window.split_seed_spin.setValue(42)
    split_form.addRow(window.split_seed_label, window.split_seed_spin)

    window.maxsamples_label = QLabel(window.tr("最大样本数"))
    window.maxsamples_spin = QSpinBox()
    window.maxsamples_spin.setRange(0, 10000000)
    window.maxsamples_spin.setValue(0)
    window.maxsamples_spin.setSpecialValueText(window.tr("0 = 全部"))
    split_form.addRow(window.maxsamples_label, window.maxsamples_spin)

    layout.addWidget(window.split_group)

    # ---- 预检状态 ----
    window.source_status_label = QLabel(window.tr("数据源状态：未配置"))
    layout.addWidget(window.source_status_label)

    layout.addStretch()

    # ---- 信号连接 ----
    window.data_file_button.clicked.connect(
        lambda: _browse_files_multi(
            window, window.data_file_input, window.data_files,
            window.tr("选择数据文件"),
            window.tr("数据文件 (*.csv *.tsv)"),
        )
    )
    window.numpy_x_button.clicked.connect(
        lambda: _browse_files_multi(
            window, window.numpy_x_input, window.numpy_x_files,
            window.tr("选择数据文件"),
            window.tr("NumPy 文件 (*.npy *.npz)"),
        )
    )
    window.numpy_y_button.clicked.connect(
        lambda: _browse_files_multi(
            window, window.numpy_y_input, window.numpy_y_files,
            window.tr("选择 y 文件"),
            window.tr("NumPy 文件 (*.npy *.npz)"),
        )
    )
    window.parquet_file_button.clicked.connect(
        lambda: _browse_files_multi(
            window, window.parquet_file_input, window.parquet_files,
            window.tr("选择数据文件"),
            window.tr("Parquet 文件 (*.parquet)"),
        )
    )
    window.source_combo.currentIndexChanged.connect(
        lambda idx: _update_source_visibility(window, idx)
    )
    window.split_mode_combo.currentIndexChanged.connect(
        lambda idx: _update_split_mode_state(window, idx)
    )
    window.numpy_x_input.textChanged.connect(
        lambda: _update_numpy_key_visibility(window)
    )
    window.numpy_y_input.textChanged.connect(
        lambda: _update_numpy_key_visibility(window)
    )

    _update_source_visibility(window, window.source_combo.currentIndex())
    _update_split_mode_state(window, window.split_mode_combo.currentIndex())
    _update_numpy_key_visibility(window)


def _browse_files_multi(window, line_edit, file_list, title, file_filter):
    """多选文件，按选择顺序存入 file_list，输入框只显示摘要。"""
    paths, _ = QFileDialog.getOpenFileNames(window, title, "", file_filter)
    if paths:
        file_list.clear()
        file_list.extend(paths)
        if hasattr(window,"studio"):
            from ui.binding import probe
            probe(window.studio)
        line_edit.setText(window.tr("已选 %d 个文件") % len(paths))
    else:
        file_list.clear()
        line_edit.setText("")
        if hasattr(window,'studio') and (file_list is window.numpy_x_files or file_list is window.numpy_y_files):
            from ui.binding import probe
            probe(window.studio)


def _update_source_visibility(window, idx):
    """切换数据源时，只显示对应的参数组。划分设置始终显示。"""
    window.data_group.setVisible(idx == 0)
    window.numpy_group.setVisible(idx == 1)
    window.builtin_group.setVisible(idx == 2)
    window.parquet_group.setVisible(idx == 3)


def _update_split_mode_state(window, idx):
    """按时序划分时，分层抽样和随机种子不适用，置灰。"""
    temporal = (idx == 1)
    window.split_stratify_check.setEnabled(not temporal)
    window.split_seed_label.setEnabled(not temporal)
    window.split_seed_spin.setEnabled(not temporal)


def _update_numpy_key_visibility(window):
    """单文件模式（恰好选了 1 个 .npz 且 y 为空）时，才显示键名输入框。"""
    single_npz = (
        len(window.numpy_x_files) == 1
        and window.numpy_x_files[0].lower().endswith(".npz")
        and not window.numpy_y_files
    )
    window.numpy_x_key_label.setVisible(single_npz)
    window.numpy_x_key_input.setVisible(single_npz)
    window.numpy_y_key_label.setVisible(single_npz)
    window.numpy_y_key_input.setVisible(single_npz)


def params_split_mode_is_random(window):
    return window.split_mode_combo.currentIndex() == 0


def collect_data_source_params(window):
    """从样本载入 tab 收集参数，返回与适配器构造参数对应的 dict。"""
    source = window.source_combo.currentIndex()
    # 0=CSV, 1=NumPy, 2=内置, 3=Parquet

    params = {
        "source": ["csv", "numpy", "builtin", "parquet","demo","events"][source],
        "split_mode": ["random", "temporal"][
            window.split_mode_combo.currentIndex()
        ],
        "split_train": window.split_train_spin.value() / 100.0,
        "split_val": window.split_val_spin.value() / 100.0,
        "split_test": window.split_test_spin.value() / 100.0,
        "stratify": (
            window.split_stratify_check.isChecked()
            and params_split_mode_is_random(window)
        ),
        "seed": window.split_seed_spin.value(),
        "max_samples": window.maxsamples_spin.value(),
    }

    if source == 0:
        params.update({
            "file_paths": list(window.data_files),
        })
    elif source == 1:
        single_npz = (
            len(window.numpy_x_files) == 1
            and window.numpy_x_files[0].lower().endswith(".npz")
            and not window.numpy_y_files
        )
        params.update({
            "x_paths": list(window.numpy_x_files),
            "y_paths": list(window.numpy_y_files) or None,
            "x_key": (
                window.numpy_x_key_input.text().strip() or None
            ) if single_npz else None,
            "y_key": (
                window.numpy_y_key_input.text().strip() or None
            ) if single_npz else None,
            "normalize": (
                "divide_255"
                if window.numpy_normalize_combo.currentIndex() == 0
                else "none"
            ),
            "add_channel_dim": window.numpy_channel_check.isChecked(),
            "label_transform": ["none", "binary_any", "argmax"][
                window.numpy_label_tf_combo.currentIndex()
            ],
        })
    elif source == 2:
        params.update({
            "dataset": window.builtin_dataset_combo.currentText(),
            "input_format": ["image", "feature_vector"][
                window.builtin_format_combo.currentIndex()
            ],
        })
    elif source == 3:
        params.update({
            "file_paths": list(window.parquet_files),
        })

    return params