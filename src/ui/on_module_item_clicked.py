def on_module_item_clicked(window, item, column):
    parent_item = item.parent()

    if parent_item is None:
        return

    module_name = item.text(column)
    selected=getattr(window.studio,"selected",None)
    if selected:
        from ui.canvas_context_menu import insert
        insert(window,selected.index+1,module_name)
    else:
        window._on_module_selected(module_name)