from PySide6.QtWidgets import QDialog
from ui.module_parameter_dialog.input_layer import (
    InputLayerDialog,
)



def edit(window, module):
    dialog = InputLayerDialog(
        window,
        module.params,
        parent=window,
    )


    if dialog.exec() != QDialog.DialogCode.Accepted:
        return False


    if not dialog.validate():
        return False


    module.follow_sample = bool(dialog.detected and dialog.get_typed_parameters()==dialog.detected)
    module.params.clear()
    module.params.update(
        dialog.get_typed_parameters()
    )


    return True