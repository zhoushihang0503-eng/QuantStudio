from ui.module_parameter_dialog.maxpool1d import (
    MaxPool1dParameterDialog,
)


def edit(window, module):
    dialog = MaxPool1dParameterDialog(
        window,
        module.params,
    )
    if dialog.exec() != dialog.DialogCode.Accepted:
        return False
    module.params.update(dialog.get_typed_parameters())
    return True