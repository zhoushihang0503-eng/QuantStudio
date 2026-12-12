from PySide6.QtWidgets import QMenu


def show_context_menu(item, event):
    window = item.window

    if window is None:
        return

    from ui.canvas_context_menu import (
        insert_module_before,
        insert_module_after,
        replace_module_at,
        remove_module_at,
    )

    menu = QMenu()

    menu.addAction(
        "在此模块前插入…",
        lambda: insert_module_before(
            window,
            item.index,
        ),
    )
    menu.addAction(
        "在此模块后插入…",
        lambda: insert_module_after(
            window,
            item.index,
        ),
    )
    menu.addAction(
        "替换此模块…",
        lambda: replace_module_at(
            window,
            item.index,
        ),
    )
    menu.addSeparator()
    menu.addAction(
        "删除此模块",
        lambda: remove_module_at(
            window,
            item.index,
        ),
    )

    menu.exec(event.screenPos())