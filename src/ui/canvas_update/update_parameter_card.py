from core.module_registry import (
    get_module_type_by_display_name,
    has_module_capability,
)
from ui.canvas_update.format_shape import (
    format_shape,
)
from ui.module_parameter_summary import (
    get_module_summary,
)

def update_parameter_card(
    block,
    index,
    output_shapes,
    shape_errors,
):
    module = block.module

    module_type = get_module_type_by_display_name(
        module.name
    )

    if not has_module_capability(
        module_type,
        "parameter_card",
    ):
        return

    if block.parameter_card is None:
        return

    previous_shape = (
        output_shapes[index - 1]
        if index > 0
        else None
    )

    resolved_channels = (
        previous_shape.channels
        if previous_shape is not None
        else None
    )

    summary = get_module_summary(
        module,
        resolved_channels=resolved_channels,
    )

    error = shape_errors[index]

    if error is None:
        output_text = (
            "Output shape: "
            f"{format_shape(
                output_shapes[index],
                module=module,
            )}"
        )
    else:
        output_text = (
            "Output shape: cannot be inferred\n"
            f"Reason: {error}"
        )

    block.parameter_card.set_summary(
        f"{summary}\n{output_text}"
    )

    block.parameter_card.setToolTip(
        error or output_text
    )