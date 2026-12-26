from core.check_workflow_sequence import (
    check_workflow_sequence,
)
from ui.canvas_update.collect_output_shapes import (
    collect_output_shapes,
)
from ui.canvas_update.create_module_blocks import (
    create_module_blocks,
)
from ui.canvas_update.draw_connections import (
    draw_connections,
)
from ui.canvas_update.fit_scene import (
    fit_scene,
)
from ui.canvas_update.layout_module_blocks import (
    layout_module_blocks,
)
from ui.canvas_update.merge_shape_error_states import (
    merge_shape_error_states,
)
from ui.canvas_update.prepare_scene import (
    prepare_scene,
)


def update_model_canvas(window):
    if hasattr(window,"studio"): window.studio.record()
    scene = window.model_canvas_scene
    modules = window.workflow.modules

    prepare_scene(scene, modules)

    check_result = check_workflow_sequence(modules)
    module_states = check_result["module_states"]
    connection_states = check_result["connection_states"]

    if not modules:
        fit_scene(scene)
        return

    output_shapes, shape_errors = collect_output_shapes(window)

    merge_shape_error_states(
        modules, shape_errors, module_states, connection_states
    )

    blocks = create_module_blocks(
        window, module_states, output_shapes, shape_errors
    )

    layout_module_blocks(blocks)

    draw_connections(
        window, blocks, output_shapes, shape_errors, connection_states
    )

    fit_scene(scene)