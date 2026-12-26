from PySide6.QtWidgets import QDialog
from ui.module_selection_dialog import ModuleSelectionDialog
from ui.update_module_item_states import reason
from ui.update_model_canvas import update_model_canvas
from ui.module_parameter_editor import edit_module,get_parameter_editor


def insert_module_before(window,index):
    choose(window,index,False)


def insert_module_after(window,index):
    choose(window,index+1,False)


def replace_module_at(window,index):
    choose(window,index,True)


def choose(window,index,replace):
    dialog=ModuleSelectionDialog(window,'Replace' if replace else 'Insert')
    for i in range(dialog.module_list.count()):
        item=dialog.module_list.item(i)
        from PySide6.QtCore import Qt
        if not item.data(Qt.UserRole):continue
        msg=reason(window,item.text(),index,replace)
        if msg:
            item.setFlags(Qt.NoItemFlags)
            item.setToolTip(msg)
    if dialog.exec()==QDialog.Accepted and dialog.selected_module():
        insert(window,index,dialog.selected_module(),replace)


def insert(window,index,name,replace=False):
    msg=reason(window,name,index,replace)
    if msg:
        window.statusBar().showMessage(msg)
        return
    modules=window.workflow.modules
    before=modules[:]
    m=window.workflow.replace_module(index,name) if replace else window.workflow.insert_module(index,name)
    if get_parameter_editor(name) and not edit_module(window,m):
        modules[:]=before
        return
    update_model_canvas(window)


def remove_module_at(window,index):
    if 0<=index<len(window.workflow.modules):
        window.workflow.remove_module(index)
        update_model_canvas(window)