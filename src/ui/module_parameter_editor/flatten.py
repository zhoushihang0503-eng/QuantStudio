from ui.module_parameter_dialog.flatten import (
    FlattenParameterDialog,
)





def edit(window, module):
    dialog = FlattenParameterDialog(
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