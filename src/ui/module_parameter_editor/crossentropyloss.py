from PySide6.QtWidgets import QDialog

from core.shape_inference.propagation import (
    get_output_shape,
)
from ui.module_parameter_dialog.crossentropyloss import (
    CrossEntropyLossParameterDialog,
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

    previous_output_channels = None

    if index > 0:
        try:
            previous_shape = get_output_shape(
                window,
                index - 1,
            )

            if previous_shape is not None:
                previous_output_channels = (
                    previous_shape.channels
                )

        except (
            ValueError,
            IndexError,
        ) as error:
            window.log_view.appendPlainText(
                "Failed to get the previous "
                "module's output channels "
                "while editing CrossEntropyLoss: "
                f"{error}"
            )

    dialog = CrossEntropyLossParameterDialog(
        parent=window,
        params=module.params,
        previous_output_channels=(
            previous_output_channels
        ),
    )

    while True:
        if dialog.exec() != (
            QDialog.DialogCode.Accepted
        ):
            return False

        if not dialog.validate(
            previous_output_channels
        ):
            continue

        parameters = (
            dialog.get_typed_parameters(
                previous_output_channels
            )
        )

        module.params.update(parameters)

        return True