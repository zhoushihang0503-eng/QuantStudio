def retranslate_workflow_tabs(window):
    if not hasattr(
        window,
        "workflow_tabs",
    ):
        return



    window.workflow_tabs.setTabText(
        0,
        window.tr("样本输入"),
    )



    window.workflow_tabs.setTabText(
        1,
        window.tr("输入参数与标签"),
    )



    window.workflow_tabs.setTabText(
        2,
        window.tr("模型结构设计"),
    )



    window.workflow_tabs.setTabText(
        3,
        window.tr("训练参数设置"),
    )



    window.workflow_tabs.setTabText(
        4,
        window.tr("训练与结果"),
    )