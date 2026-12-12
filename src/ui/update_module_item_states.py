from PySide6.QtCore import Qt


def update_module_item_states(window):
    """保持所有模块库条目始终可点击。

    由于工作流允许出现非法模块，模块库不再根据
    当前工作流状态禁用或变灰。非法性将在画布中
    通过红色警示显示。
    """

    for row in range(window.module_tree.topLevelItemCount()):
        category_item = window.module_tree.topLevelItem(row)

        for child_index in range(category_item.childCount()):
            module_item = category_item.child(child_index)

            module_item.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
            )