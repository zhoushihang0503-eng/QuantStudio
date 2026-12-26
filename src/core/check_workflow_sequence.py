from core.get_allowed_next_modules import (
    CATEGORY_NEXT,
)
from core.module_registry import (
    get_module_definition,
    get_module_type_by_display_name,
)



MODULE_STATES = {
    "OK": "ok",
    "WARNING": "warning",
}


CONNECTION_STATES = {
    "OK": "ok",
    "WARNING": "warning",
}



def get_module_category(module_name):
    try:
        module_type = (
            get_module_type_by_display_name(
                module_name
            )
        )
    except ValueError:
        return None


    definition = get_module_definition(
        module_type
    )


    return definition["category"]



def is_valid_connection(
    current_name,
    next_name,
):
    current_category = get_module_category(
        current_name
    )
    next_category = get_module_category(
        next_name
    )


    if current_category is None:
        return False


    if next_category is None:
        return False


    allowed_categories = CATEGORY_NEXT.get(
        current_category,
        set(),
    )


    return next_category in allowed_categories



def check_workflow_sequence(modules):
    """检查完整工作流序列，返回模块与连接的警示状态。"""


    module_count = len(modules)


    module_states = [
        MODULE_STATES["OK"]
        for _ in range(module_count)
    ]
    connection_states = [
        CONNECTION_STATES["OK"]
        for _ in range(
            max(0, module_count - 1)
        )
    ]


    if module_count == 0:
        return {
            "module_states": module_states,
            "connection_states": connection_states,
        }


    first_warning_index = None


    first_category = get_module_category(
        modules[0].name
    )


    if first_category != "input":
        first_warning_index = 0


    if first_warning_index is None:
        for index in range(module_count - 1):
            current_name = modules[index].name
            next_name = modules[index + 1].name


            if not is_valid_connection(
                current_name,
                next_name,
            ):
                first_warning_index = index + 1
                break


    if first_warning_index is not None:
        for index in range(
            first_warning_index,
            module_count,
        ):
            module_states[index] = (
                MODULE_STATES["WARNING"]
            )


        if first_warning_index > 0:
            for index in range(
                first_warning_index - 1,
                module_count - 1,
            ):
                connection_states[index] = (
                    CONNECTION_STATES["WARNING"]
                )
        else:
            connection_states = [
                CONNECTION_STATES["WARNING"]
                for _ in range(
                    max(0, module_count - 1)
                )
            ]


    return {
        "module_states": module_states,
        "connection_states": connection_states,
    }