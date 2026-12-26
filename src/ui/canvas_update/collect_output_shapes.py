from core.shape_inference.propagation import (
    get_output_shape,
)


def collect_output_shapes(window):
    """收集各模块输出形状与推断错误，不修改工作流。"""
    output_shapes = []
    shape_errors = []

    for index in range(
        len(window.workflow.modules)
    ):
        try:
            shape = get_output_shape(
                window,
                index,
            )
        except (ValueError, IndexError) as error:
            output_shapes.append(None)
            shape_errors.append(str(error))
        else:
            output_shapes.append(shape)
            shape_errors.append(None)

    return output_shapes, shape_errors