from core.module_registry import (
    get_module_type_by_display_name,
    has_module_capability,
    is_module_implemented,
)
from ui.module_parameter_card.card_item import (
    ParameterCardItem,
)



def create_parameter_card(block):
    module_type = get_module_type_by_display_name(
        block.module.name
    )


    if not is_module_implemented(
        module_type
    ):
        return None


    if not has_module_capability(
        module_type,
        "parameter_card",
    ):
        return None


    return ParameterCardItem(block)