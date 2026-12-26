from core.module_registry import get_module_capability



def get_parameter_dialog(module_type):
    return get_module_capability(
        module_type,
        "parameter_dialog",
    )