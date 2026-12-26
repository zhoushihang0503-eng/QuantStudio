from core.module_registry import (
    get_module_type_by_display_name,
    is_module_implemented,
)
from ui.canvas_update.draw_connection import (
    draw_connection,
)
from ui.canvas_update.format_shape import (
    format_shape,
)

def draw_connections(
    window,
    blocks,
    output_shapes,
    shape_errors,
    connection_states,
):
    modules = window.workflow.modules

    for index in range(1, len(blocks)):
        source_index = index - 1

        label_text = format_shape(
            output_shapes[source_index],
            module=modules[source_index],
        )

        tooltip_parts = [
            "Transfer shape: "
            f"{label_text}"
            " (channels × sequence length, excluding batch dimension)"
        ]

        source_error = shape_errors[
            source_index
        ]
        target_error = shape_errors[index]

        if (
            source_error is not None
            and _is_shape_error_module(
                modules[source_index].name
            )
        ):
            label_text = "Inference failed"
            tooltip_parts[0] = (
                "Transfer shape: unavailable"
                " (source module shape inference failed)"
            )

        if source_error is not None:
            tooltip_parts.append(
                f"Upstream inference info: {source_error}"
            )

        if target_error is not None:
            tooltip_parts.append(
                f"Downstream inference info: {target_error}"
            )

        draw_connection(
            window,
            blocks[source_index],
            blocks[index],
            state=connection_states[
                source_index
            ],
            label_text=label_text,
            tooltip_text="\n".join(
                tooltip_parts
            ),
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