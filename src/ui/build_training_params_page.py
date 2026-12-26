from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)


EXTENDED_PARAM_CANDIDATES = [
    ("lr_decay_steps", "1800", "学习率指数衰减的步长（按 batch 计）"),
    ("lr_decay_rate", "0.80", "学习率指数衰减的比率"),
    ("class_weight", "0:1,1:1.5", "类别权重，格式 类别:权重，逗号分隔"),
    ("weight_decay", "0.0001", "权重衰减（L2 正则）"),
    ("momentum", "0.9", "动量（SGD/RMSprop 用）"),
]


EXTENDED_PARAM_DEFAULTS = {
    name: default for name, default, _ in EXTENDED_PARAM_CANDIDATES
}


NAME_ROLE = Qt.UserRole
VALUE_ROLE = Qt.UserRole + 1


def build_training_params_page(window):
    layout = QVBoxLayout(window.training_params_page)

    # ---- 基本参数（直接显示，带默认值）----
    window.basic_params_group = QGroupBox(window.tr("基本参数"))
    basic_form = QFormLayout(window.basic_params_group)

    window.optimizer_label = QLabel(window.tr("优化器"))
    window.optimizer_combo = QComboBox()
    window.optimizer_combo.addItems([
        window.tr("Adam"),
        window.tr("SGD"),
        window.tr("RMSprop"),
    ])
    basic_form.addRow(window.optimizer_label, window.optimizer_combo)

    window.learning_rate_label = QLabel(window.tr("学习率"))
    window.learning_rate_spin = QDoubleSpinBox()
    window.learning_rate_spin.setDecimals(6)
    window.learning_rate_spin.setRange(0.000001, 10.0)
    window.learning_rate_spin.setSingleStep(0.0001)
    window.learning_rate_spin.setValue(0.001)
    basic_form.addRow(window.learning_rate_label, window.learning_rate_spin)

    window.batch_size_label = QLabel(window.tr("批大小"))
    window.batch_size_spin = QSpinBox()
    window.batch_size_spin.setRange(1, 100000)
    window.batch_size_spin.setValue(16)
    basic_form.addRow(window.batch_size_label, window.batch_size_spin)

    window.epochs_label = QLabel(window.tr("训练轮数（epoch）"))
    window.epochs_spin = QSpinBox()
    window.epochs_spin.setRange(1, 100000)
    window.epochs_spin.setValue(10)
    basic_form.addRow(window.epochs_label, window.epochs_spin)

    window.train_seed_label = QLabel(window.tr("随机种子"))
    window.train_seed_spin = QSpinBox()
    window.train_seed_spin.setRange(0, 999999)
    window.train_seed_spin.setValue(42)
    basic_form.addRow(window.train_seed_label, window.train_seed_spin)

    window.early_stop_label = QLabel(window.tr("早停耐心值"))
    window.early_stop_spin = QSpinBox()
    window.early_stop_spin.setRange(0, 100)
    window.early_stop_spin.setValue(0)          # 0 = 关闭
    window.early_stop_spin.setSuffix(window.tr(" 轮"))
    window.early_stop_spin.setToolTip(
        window.tr("验证损失连续多少个 epoch 不下降则提前停止；0 = 关闭早停"))
    basic_form.addRow(window.early_stop_label, window.early_stop_spin)

    window.restore_best_label = QLabel(window.tr("早停后权重"))
    window.restore_best_check = QCheckBox(window.tr("回到最佳权重"))
    window.restore_best_check.setChecked(True)
    basic_form.addRow(window.restore_best_label, window.restore_best_check)

    window.early_stop_spin.valueChanged.connect(
        lambda value: window.restore_best_check.setEnabled(value > 0)
    )
    window.restore_best_check.setEnabled(False)   # 默认耐心值 0，先置灰

    layout.addWidget(window.basic_params_group)

    # ---- 保存位置（训练结束时可再修改）----
    window.output_group = QGroupBox(window.tr("保存位置"))
    output_layout = QHBoxLayout(window.output_group)
    window.output_dir_label = QLabel(window.tr("默认保存目录（训练结束时可再修改）"))
    window.output_dir_input = QLineEdit()
    window.output_dir_input.setPlaceholderText(
        window.tr("留空 = 上次使用的位置或默认 runs 目录"))
    window.output_dir_button = QPushButton(window.tr("浏览…"))
    output_layout.addWidget(window.output_dir_label)
    output_layout.addWidget(window.output_dir_input, 1)
    output_layout.addWidget(window.output_dir_button)
    layout.addWidget(window.output_group)
    window.output_dir_button.clicked.connect(lambda: _choose_output_dir(window))

    # ---- 扩展参数（下拉选择名称，点击添加）----
    window.extended_params_group = QGroupBox(window.tr("扩展参数"))
    extended_layout = QVBoxLayout(window.extended_params_group)

    add_form = QFormLayout()

    window.extended_name_label = QLabel(window.tr("参数名"))
    window.extended_name_combo = QComboBox()
    for name, _default, desc in EXTENDED_PARAM_CANDIDATES:
        window.extended_name_combo.addItem(f"{name} ({desc})", name)
    add_form.addRow(window.extended_name_label, window.extended_name_combo)

    window.extended_value_label = QLabel(window.tr("参数值"))
    window.extended_value_input = QLineEdit()
    add_form.addRow(window.extended_value_label, window.extended_value_input)

    extended_layout.addLayout(add_form)

    add_row = QHBoxLayout()
    window.extended_add_button = QPushButton(window.tr("添加扩展参数"))
    add_row.addWidget(window.extended_add_button)
    window.extended_remove_button = QPushButton(window.tr("移除选中项"))
    add_row.addWidget(window.extended_remove_button)
    add_row.addStretch()
    extended_layout.addLayout(add_row)

    window.extended_params_list = QListWidget()
    extended_layout.addWidget(window.extended_params_list)

    layout.addWidget(window.extended_params_group)

    layout.addStretch()

    # ---- 信号连接 ----
    window.extended_name_combo.currentIndexChanged.connect(
        lambda idx: _on_extended_name_changed(window, idx)
    )
    window.extended_add_button.clicked.connect(
        lambda: _add_extended_param(window)
    )
    window.extended_remove_button.clicked.connect(
        lambda: _remove_selected_extended_param(window)
    )

    _on_extended_name_changed(window, window.extended_name_combo.currentIndex())


def _choose_output_dir(window):
    from ui.save_run_dialog import choose_directory
    path = choose_directory(window, window.output_dir_input.text().strip())
    if path:
        window.output_dir_input.setText(path)

"""
def _new_output_subfolder(window):
    from ui.save_run_dialog import new_subfolder
    path = new_subfolder(window, window.output_dir_input.text().strip())
    if path:
        window.output_dir_input.setText(path)
"""

def _on_extended_name_changed(window, idx):
    """选择参数名时，自动把该参数的默认值填入值输入框。"""
    name = window.extended_name_combo.itemData(idx)
    if name is None:
        return
    window.extended_value_input.setText(EXTENDED_PARAM_DEFAULTS.get(name, ""))


def _add_extended_param(window):
    """把当前下拉选中的参数名和值加入列表。同名参数只保留一份，重复添加则覆盖。"""
    name = window.extended_name_combo.currentData()
    value = window.extended_value_input.text().strip()
    if not name or not value:
        return

    for i in range(window.extended_params_list.count()):
        item = window.extended_params_list.item(i)
        if item.data(NAME_ROLE) == name:
            item.setText(f"{name} = {value}")
            item.setData(VALUE_ROLE, value)
            return

    item = QListWidgetItem(f"{name} = {value}")
    item.setData(NAME_ROLE, name)
    item.setData(VALUE_ROLE, value)
    window.extended_params_list.addItem(item)


def _remove_selected_extended_param(window):
    for item in window.extended_params_list.selectedItems():
        window.extended_params_list.takeItem(
            window.extended_params_list.row(item)
        )


def collect_training_params(window):
    """收集训练参数，供 compile 使用。"""
    extended = {}
    for i in range(window.extended_params_list.count()):
        item = window.extended_params_list.item(i)
        extended[item.data(NAME_ROLE)] = item.data(VALUE_ROLE)

    # 早停：专用控件优先；耐心值为 0 时不写入，行为等同不启用
    patience = window.early_stop_spin.value()
    if patience > 0:
        extended["early_stopping_patience"] = str(patience)
        extended["early_stopping_restore_best"] = (
            "True" if window.restore_best_check.isChecked() else "False")

    return {
        "optimizer": ["adam", "sgd", "rmsprop","adamw"][
            window.optimizer_combo.currentIndex()
        ],
        "learning_rate": window.learning_rate_spin.value(),
        "batch_size": window.batch_size_spin.value(),
        "epochs": window.epochs_spin.value(),
        "seed": window.train_seed_spin.value(),
        "extended_params": extended,
        "output_dir": window.output_dir_input.text().strip(),
    }