from core.shape_inference.propagation import (
    get_output_shape,
)
from ui.module_parameter_dialog.lstm import (
    LSTMParameterDialog,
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
            "Cannot edit: the current module is not in the workflow"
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
        except (ValueError, IndexError) as error:
            window.log_view.appendPlainText(
                "Failed to get the previous module's output channels "
                "while editing LSTM: "
                f"{error}"
            )

    dialog = LSTMParameterDialog(
        parent=window,
        params=module.params,
        previous_output_channels=previous_output_channels,
    )

    while dialog.exec() == dialog.DialogCode.Accepted:
        try:
            parameters = (
                dialog.get_typed_parameters(
                    previous_output_channels
                )
            )
        except ValueError as error:
            dialog.show_error(str(error))
            continue

        module.params.update(parameters)
        return True

    return False