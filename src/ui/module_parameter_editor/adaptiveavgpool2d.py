from ui.module_parameter_dialog.adaptiveavgpool2d import (
    AdaptiveAvgPool2dParameterDialog,
)


def edit(window, module):
    dialog = AdaptiveAvgPool2dParameterDialog(
        window,
        module.params,
    )
    if dialog.exec() != dialog.DialogCode.Accepted:
        return False
    module.params.update(dialog.get_typed_parameters())
    return True