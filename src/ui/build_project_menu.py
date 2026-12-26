"""在语言工具栏旁添加“项目”下拉菜单：保存项目 / 载入项目。"""
from ui.project_io import (
    QMenu, QToolBar, QToolButton, load_project, save_project,
)


def build_project_menu(window):
    button = QToolButton(window)
    button.setText(window.tr("项目"))
    mode = getattr(QToolButton, "ToolButtonPopupMode", QToolButton)
    button.setPopupMode(mode.InstantPopup)

    menu = QMenu(button)
    window.project_save_action = menu.addAction(
        window.tr("保存项目…"), lambda: save_project(window)
    )
    window.project_load_action = menu.addAction(
        window.tr("载入项目…"), lambda: load_project(window)
    )
    button.setMenu(menu)

    toolbars = window.findChildren(QToolBar)
    if toolbars:
        toolbar = toolbars[0]
        toolbar.addSeparator()
        toolbar.addWidget(button)
    else:
        window.menuBar().setCornerWidget(button)

    window.project_menu_button = button
    window.project_menu = menu
    return button


def retranslate_project_menu(window):
    button = getattr(window, "project_menu_button", None)
    if button is None:
        return
    button.setText(window.tr("项目"))
    window.project_save_action.setText(window.tr("保存项目…"))
    window.project_load_action.setText(window.tr("载入项目…"))