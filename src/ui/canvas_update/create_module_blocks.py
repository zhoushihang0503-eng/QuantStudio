from ui.canvas_items import ModuleBlockItem
from ui.canvas_update.update_parameter_card import (
    update_parameter_card,
)



def create_module_blocks(
    window,
    module_states,
    output_shapes,
    shape_errors,
):
    scene = window.model_canvas_scene
    blocks = []


    for index, module in enumerate(
        window.workflow.modules
    ):
        block = ModuleBlockItem(
            module,
            window,
            index,
            module_states[index],
        )
        scene.addItem(block)


        update_parameter_card(
            block,
            index,
            output_shapes,
            shape_errors,
        )


        error = shape_errors[index]


        if error is not None:
            block.setToolTip(error)


        blocks.append(block)


    return blocks