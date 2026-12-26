from PySide6.QtWidgets import QTabWidget, QWidget

from ui.build_inference_page import build_inference_page


# 页签索引，其他文件需要按位置访问页签时统一引用这里
TAB_SAMPLE_INPUT = 1
TAB_INPUT_DEFINITION = 2
TAB_MODEL_DESIGN = 3
TAB_TRAINING_PARAMS = 4
TAB_TRAINING_RESULT = 5
TAB_INFERENCE = 6



def build_workflow_tabs(window):
    window.workflow_tabs = QTabWidget()


    window.task_page = QWidget()
    window.workflow_tabs.addTab(window.task_page,"Task Definition")
    window.sample_input_page = QWidget()
    window.input_definition_page = QWidget()
    window.model_design_page = QWidget()
    window.training_params_page = QWidget()
    window.training_result_page = QWidget()
    window.inference_page = QWidget()


    window.workflow_tabs.addTab(
        window.sample_input_page,
        window.tr("样本输入"),
    )
    window.workflow_tabs.addTab(
        window.input_definition_page,
        window.tr("输入参数与标签"),
    )
    window.workflow_tabs.addTab(
        window.model_design_page,
        window.tr("模型结构设计"),
    )
    window.workflow_tabs.addTab(
        window.training_params_page,
        window.tr("训练参数设置"),
    )
    window.workflow_tabs.addTab(
        window.training_result_page,
        window.tr("训练与结果"),
    )
    window.workflow_tabs.addTab(
        window.inference_page,
        window.tr("推理"),
    )


    window.setCentralWidget(window.workflow_tabs)

    # 推理页内容在此直接构建（其余页由 main_window 逐个构建）
    build_inference_page(window)