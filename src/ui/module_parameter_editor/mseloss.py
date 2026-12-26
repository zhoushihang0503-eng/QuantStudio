from PySide6.QtWidgets import QDialog

from ui.module_parameter_dialog.mseloss import (
    MSELossParameterDialog,
)

def edit(window, module):
    index = next(
        (
            index
            for index, current
            in enumerate(window.workflow.modules)
            if current is module
        ),
        None,
    )

    if index is None:
        window.statusBar().showMessage(
            "Cannot edit: the current module "
            "is not in the workflow"
        )
        return False

    dialog = MSELossParameterDialog(
        parent=window,
        params=module.params,
    )

    while True:
        if dialog.exec() != (
            QDialog.DialogCode.Accepted
        ):
            return False

        if not dialog.validate():
            continue

        parameters = (
            dialog.get_typed_parameters()
        )

        module.params.update(parameters)

        return True