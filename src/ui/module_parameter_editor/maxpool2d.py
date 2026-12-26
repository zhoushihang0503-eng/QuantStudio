from ui.module_parameter_dialog.maxpool2d import (
    MaxPool2dParameterDialog,
)


def edit(window, module):
    dialog = MaxPool2dParameterDialog(
        window,
        module.params,
    )
    if dialog.exec() != dialog.DialogCode.Accepted:
        return False
    module.params.update(dialog.get_typed_parameters())
    return True