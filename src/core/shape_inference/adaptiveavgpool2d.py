import ast
from core.shape_inference.tensor_shape import TensorShape


def _parse_output_size(value):
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            raise ValueError(
                "AdaptiveAvgPool2d output_size must be "
                "a positive integer or a pair (H, W)"
            ) from None
    if type(value) is int:
        if value <= 0:
            raise ValueError(
                "AdaptiveAvgPool2d output_size must be a positive integer"
            )
        return value, value
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(
            "AdaptiveAvgPool2d output_size must be "
            "a positive integer or a pair (H, W)"
        )
    for item in value:
        if item is not None and (
            type(item) is not int or item <= 0
        ):
            raise ValueError(
                "AdaptiveAvgPool2d each output_size dimension must be "
                "a positive integer or None"
            )
    return tuple(value)


def infer_adaptiveavgpool2d_output(module, input_shape):
    if input_shape is None:
        raise ValueError(
            "AdaptiveAvgPool2d requires an input shape"
        )
    if input_shape.channels is None:
        raise ValueError(
            "AdaptiveAvgPool2d requires known input channels"
        )
    if input_shape.height is None:
        raise ValueError(
            "AdaptiveAvgPool2d requires known input height"
        )
    if input_shape.width is None:
        raise ValueError(
            "AdaptiveAvgPool2d requires known input width"
        )
    if (
        input_shape.channels <= 0
        or input_shape.height <= 0
        or input_shape.width <= 0
    ):
        raise ValueError(
            "AdaptiveAvgPool2d requires positive channels, height, and width"
        )
    output_height, output_width = _parse_output_size(
        module.params.get("output_size", 1)
    )
    if output_height is None:
        output_height = input_shape.height
    if output_width is None:
        output_width = input_shape.width
    return TensorShape(
        channels=input_shape.channels,
        length=input_shape.length,
        height=output_height,
        width=output_width,
    )