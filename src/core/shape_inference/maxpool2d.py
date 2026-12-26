import ast
from core.shape_inference.tensor_shape import TensorShape


def _parse_spatial_parameter(name, value, minimum=1, allow_none=False):
    if allow_none and (
        value is None
        or (
            isinstance(value, str)
            and value.strip().lower() in {"", "none"}
        )
    ):
        return None
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value.strip())
        except (ValueError, SyntaxError):
            raise ValueError(
                f"MaxPool2d {name} must be an integer or a pair of integers"
            ) from None
    if type(value) is int:
        items = (value,)
        result = value
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        items = tuple(value)
        result = items
    else:
        raise ValueError(
            f"MaxPool2d {name} must be an integer or a pair of integers"
        )
    if any(type(item) is not int for item in items):
        raise ValueError(
            f"MaxPool2d {name} must contain integers only"
        )
    if any(item < minimum for item in items):
        requirement = "positive" if minimum == 1 else "non-negative"
        raise ValueError(
            f"MaxPool2d {name} must contain {requirement} integers"
        )
    return result


def _parse_boolean(name, value):
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    raise ValueError(
        f"MaxPool2d {name} must be True or False"
    )


def _as_pair(value):
    return (value, value) if isinstance(value, int) else value


def _get_output_size(input_size, kernel, stride, padding, dilation, ceil_mode):
    numerator = input_size + 2 * padding - dilation * (kernel - 1) - 1
    if ceil_mode:
        output_size = (numerator + stride - 1) // stride + 1
        if (output_size - 1) * stride >= input_size + padding:
            output_size -= 1
    else:
        output_size = numerator // stride + 1
    if output_size <= 0:
        raise ValueError(
            "MaxPool2d output size must be positive; "
            "check input size, kernel_size, stride, padding, and dilation"
        )
    return output_size


def infer_maxpool2d_output(module, input_shape):
    if input_shape is None:
        raise ValueError(
            "MaxPool2d requires an input shape"
        )
    if input_shape.channels is None:
        raise ValueError(
            "MaxPool2d requires known input channels"
        )
    if input_shape.height is None:
        raise ValueError(
            "MaxPool2d requires known input height"
        )
    if input_shape.width is None:
        raise ValueError(
            "MaxPool2d requires known input width"
        )
    if (
        input_shape.channels <= 0
        or input_shape.height <= 0
        or input_shape.width <= 0
    ):
        raise ValueError(
            "MaxPool2d requires positive channels, height, and width"
        )
    params = module.params
    kernel = _as_pair(_parse_spatial_parameter(
        "kernel_size", params.get("kernel_size", 2)
    ))
    stride_value = _parse_spatial_parameter(
        "stride", params.get("stride", None), allow_none=True
    )
    stride = kernel if stride_value is None else _as_pair(stride_value)
    padding = _as_pair(_parse_spatial_parameter(
        "padding", params.get("padding", 0), minimum=0
    ))
    dilation = _as_pair(_parse_spatial_parameter(
        "dilation", params.get("dilation", 1)
    ))
    ceil_mode = _parse_boolean(
        "ceil_mode", params.get("ceil_mode", False)
    )
    _parse_boolean(
        "return_indices", params.get("return_indices", False)
    )
    if any(
        pad > size // 2
        for pad, size in zip(padding, kernel)
    ):
        raise ValueError(
            "MaxPool2d each padding value must not exceed "
            "the corresponding kernel_size // 2"
        )
    output_height = _get_output_size(
        input_shape.height,
        kernel[0],
        stride[0],
        padding[0],
        dilation[0],
        ceil_mode,
    )
    output_width = _get_output_size(
        input_shape.width,
        kernel[1],
        stride[1],
        padding[1],
        dilation[1],
        ceil_mode,
    )
    return TensorShape(
        channels=input_shape.channels,
        length=input_shape.length,
        height=output_height,
        width=output_width,
    )