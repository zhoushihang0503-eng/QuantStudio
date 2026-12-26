from ui.module_parameter_dialog.adaptiveavgpool1d import (
    AdaptiveAvgPool1dParameterDialog,
)


def edit(window, module):
    dialog = AdaptiveAvgPool1dParameterDialog(
        window,
        module.params,
    )
    if dialog.exec() != dialog.DialogCode.Accepted:
        return False
    module.params.update(dialog.get_typed_parameters())
    return True