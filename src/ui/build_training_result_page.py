from PySide6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
)

from ui.build_training_charts import create_training_charts
from ui.build_training_results import create_training_results

PROCESS_INDEX = 0
RESULT_INDEX = 1


def build_training_result_page(window):
    layout = QVBoxLayout(window.training_result_page)

    window.train_button = QPushButton("开始训练")
    window.train_button.clicked.connect(
        window._start_training
    )

    window.resume_training_button = QPushButton("继续训练…")
    window.resume_training_button.setToolTip(
        "选择已有的运行目录，载入其权重与训练参数后继续训练"
    )
    window.resume_training_button.clicked.connect(
        lambda: _on_resume_clicked(window)
    )

    window.stop_training_button = QPushButton("中止训练")
    window.stop_training_button.setEnabled(False)
    window.stop_training_button.clicked.connect(
        lambda: _on_stop_clicked(window)
    )

    # 视图切换：两个始终可见的互斥按钮
    window.view_process_button = QPushButton("训练过程")
    window.view_process_button.setCheckable(True)
    window.view_process_button.setChecked(True)
    window.view_result_button = QPushButton("训练结果")
    window.view_result_button.setCheckable(True)
    window.view_result_button.setEnabled(False)
    view_group = QButtonGroup(window.training_result_page)
    view_group.setExclusive(True)
    view_group.addButton(window.view_process_button)
    view_group.addButton(window.view_result_button)
    window.view_process_button.clicked.connect(
        lambda: show_process_view(window)
    )
    window.view_result_button.clicked.connect(
        lambda: show_result_view(window)
    )

    from PySide6.QtWidgets import QComboBox
    window.progress_axis=QComboBox()
    window.progress_axis.addItems(['Epoch','Global step','Samples processed','Train + validation (s)'])
    window.progress_axis.currentIndexChanged.connect(lambda i:getattr(window.training_charts,'change_axis',lambda *_:None)(i))
    button_layout = QHBoxLayout()
    button_layout.addWidget(window.train_button)
    button_layout.addWidget(window.resume_training_button)
    button_layout.addWidget(window.stop_training_button)
    button_layout.addWidget(window.progress_axis)
    from ui.performance import show
    window.speed_button=QPushButton('Performance')
    window.speed_button.clicked.connect(lambda:show(window))
    button_layout.addWidget(window.speed_button)
    button_layout.addStretch()
    button_layout.addWidget(window.view_process_button)
    button_layout.addWidget(window.view_result_button)

    layout.addLayout(button_layout)

    window.training_status_label = QLabel("尚未开始训练")
    layout.addWidget(window.training_status_label)

    window.training_charts = create_training_charts()
    window.training_results = create_training_results()
    window.training_stack = QStackedWidget()
    window.training_stack.addWidget(window.training_charts)   # 0：训练过程
    window.training_stack.addWidget(window.training_results)  # 1：训练结果
    layout.addWidget(window.training_stack, 1)


def _on_stop_clicked(window):
    # 延迟导入，避免与 start_training 循环导入
    from ui.start_training import stop_training
    stop_training(window)


def _on_resume_clicked(window):
    from ui.start_training import resume_training
    resume_training(window)


def show_process_view(window):
    window.training_stack.setCurrentIndex(PROCESS_INDEX)
    window.view_process_button.setChecked(True)


def show_result_view(window):
    window.training_stack.setCurrentIndex(RESULT_INDEX)
    window.view_result_button.setChecked(True)


def set_result_available(window, available):
    window.view_result_button.setEnabled(bool(available))


