def on_module_item_clicked(window, item, column):
    parent_item = item.parent()

    if parent_item is None:
        return

    module_name = item.text(column)
    window._on_module_selected(module_name)