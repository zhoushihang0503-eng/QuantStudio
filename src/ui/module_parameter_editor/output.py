from ui.module_parameter_dialog.output import (
    OutputParameterDialog,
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

    dialog = OutputParameterDialog(
        parent=window,
        params=module.params,
    )

    if dialog.exec():
        module.params.update(
            dialog.get_parameters()
        )
        return True

    return False