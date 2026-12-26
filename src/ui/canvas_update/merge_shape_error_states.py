from core.module_registry import (
    get_module_type_by_display_name,
    is_module_implemented,
)



def merge_shape_error_states(
    modules,
    shape_errors,
    module_states,
    connection_states,
):
    for index, module in enumerate(modules):
        if not _is_shape_error_module(
            module.name
        ):
            continue


        if shape_errors[index] is None:
            continue


        module_states[index] = "warning"


        if index > 0:
            connection_states[index - 1] = (
                "warning"
            )



def _is_shape_error_module(module_name):
    try:
        module_type = (
            get_module_type_by_display_name(
                module_name
            )
        )
    except ValueError:
        return False


    return is_module_implemented(
        module_type
    )