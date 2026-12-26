from ui.module_parameter_dialog.batchnorm2d import (
    BatchNorm2dParameterDialog,
)


def edit(window, module):
    dialog = BatchNorm2dParameterDialog(
        window,
        module.params,
    )
    if dialog.exec() != dialog.DialogCode.Accepted:
        return False
    parameters = dialog.get_typed_parameters()
    module.params.pop("extra_params", None)
    module.params.update(parameters)
    return True