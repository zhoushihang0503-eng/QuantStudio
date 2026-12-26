from PySide6.QtWidgets import (
    QComboBox,
    QLabel,
    QToolBar,
)





def build_language_toolbar(window):
    toolbar = QToolBar(
        window.tr("语言")
    )



    toolbar.setMovable(False)
    window.addToolBar(toolbar)



    window.language_label = QLabel(
        window.tr("语言：")
    )



    window.language_selector = QComboBox()



    window.language_selector.addItem(
        window.tr("中文"),
        "zh_CN",
    )



    window.language_selector.addItem(
        window.tr("EN"),
        "en",
    )



    window.language_selector.currentIndexChanged.connect(
        window._on_language_changed
    )



    toolbar.addWidget(
        window.language_label
    )



    toolbar.addWidget(
        window.language_selector
    )