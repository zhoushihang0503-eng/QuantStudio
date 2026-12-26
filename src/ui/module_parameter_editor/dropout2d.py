from ui.module_parameter_dialog.dropout2d import (
    Dropout2dParameterDialog,
)




def edit(window, module):
    dialog = Dropout2dParameterDialog(
        window,
        module.params,
    )



    if dialog.exec() != (
        dialog.DialogCode.Accepted
    ):
        return False



    if not dialog.validate():
        return False



    module.params.update(
        dialog.get_typed_parameters()
    )



    return True