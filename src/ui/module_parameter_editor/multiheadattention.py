from ui.module_parameter_dialog.multiheadattention import (
    MultiheadAttentionParameterDialog,
)
from core.shape_inference.propagation import (
    get_output_shape,
)





def edit(window, module):
    workflow = window.workflow



    index = None



    for i, item in enumerate(
        workflow.modules
    ):
        if item is module:
            index = i
            break



    if index is None:
        return False



    previous_output_channels = None



    if index > 0:
        try:
            previous_shape = get_output_shape(
                window,
                index - 1,
            )



            previous_output_channels = (
                previous_shape.channels
            )
        except (
            ValueError,
            IndexError,
        ):
            previous_output_channels = None



    while True:
        dialog = MultiheadAttentionParameterDialog(
            window,
            module.params,
            previous_output_channels,
        )



        if dialog.exec() != (
            dialog.DialogCode.Accepted
        ):
            return False



        if not dialog.validate(
            previous_output_channels
        ):
            continue



        module.params.update(
            dialog.get_typed_parameters(
                previous_output_channels
            )
        )



        return True