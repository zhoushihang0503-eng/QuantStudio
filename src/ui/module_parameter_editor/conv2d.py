from ui.module_parameter_dialog.conv2d import (
    Conv2dParameterDialog,
)

def edit(window, module):
    dialog = Conv2dParameterDialog(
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