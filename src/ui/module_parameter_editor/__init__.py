from core.module_registry import (
    get_module_capability,
    get_module_type_by_display_name,
    has_module_capability,
    is_module_implemented,
)



def get_parameter_editor(module_name):
    module_type = get_module_type_by_display_name(
        module_name
    )


    if not is_module_implemented(
        module_type
    ):
        return None


    if not has_module_capability(
        module_type,
        "parameter_editor",
    ):
        return None


    return get_module_capability(
        module_type,
        "parameter_editor",
    )



def edit_module(window, module):
    editor = get_parameter_editor(
        module.name
    )


    if editor is None:
        return False


    return editor(
        window,
        module,
    )