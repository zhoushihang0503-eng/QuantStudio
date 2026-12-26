from ui.module_parameter_dialog.sigmoid import (
    SigmoidParameterDialog,
)





def edit(window, module):
    dialog = SigmoidParameterDialog(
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