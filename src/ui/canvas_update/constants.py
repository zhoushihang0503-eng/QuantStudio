from core.module_registry import (
    is_module_implemented,
)



MARGIN = 50
HORIZONTAL_GAP = 100
VERTICAL_GAP = 100
BLOCKS_PER_ROW = 4




def is_shape_error_module(module_name):
    """判断模块是否已接入画布形状错误反馈。"""


    from core.module_registry import (
        get_module_type_by_display_name,
    )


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