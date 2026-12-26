from core.shape_inference.tensor_shape import TensorShape


def _parse_integer(name, value, minimum=1):
    text = str(value).strip()
    try:
        result = int(text)
    except ValueError:
        raise ValueError(
            f"MaxPool1d {name} must be an integer"
        ) from None
    if result < minimum:
        requirement = (
            "a positive integer"
            if minimum == 1
            else "a non-negative integer"
        )
        raise ValueError(
            f"MaxPool1d {name} must be {requirement}"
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
        f"MaxPool1d {name} must be True or False"
    )


def infer_maxpool1d_output(module, input_shape):
    if input_shape is None:
        raise ValueError(
            "MaxPool1d requires an input shape"
        )
    if input_shape.channels is None:
        raise ValueError(
            "MaxPool1d requires known input channels"
        )
    if input_shape.length is None:
        raise ValueError(
            "MaxPool1d requires a known input sequence length"
        )
    if input_shape.channels <= 0 or input_shape.length <= 0:
        raise ValueError(
            "MaxPool1d requires positive channels and sequence length"
        )
    if input_shape.height is not None or input_shape.width is not None:
        raise ValueError(
            "MaxPool1d requires sequence input, not image input"
        )
    params = module.params
    kernel_size = _parse_integer(
        "kernel_size", params.get("kernel_size", 2)
    )
    stride_value = params.get("stride", None)
    if (
        stride_value is None
        or str(stride_value).strip().lower() in {"", "none"}
    ):
        stride = kernel_size
    else:
        stride = _parse_integer("stride", stride_value)
    padding = _parse_integer(
        "padding", params.get("padding", 0), minimum=0
    )
    dilation = _parse_integer(
        "dilation", params.get("dilation", 1)
    )
    ceil_mode = _parse_boolean(
        "ceil_mode", params.get("ceil_mode", False)
    )
    _parse_boolean(
        "return_indices", params.get("return_indices", False)
    )
    if padding > kernel_size // 2:
        raise ValueError(
            "MaxPool1d padding must not exceed kernel_size // 2"
        )
    numerator = (
        input_shape.length
        + 2 * padding
        - dilation * (kernel_size - 1)
        - 1
    )
    if ceil_mode:
        output_length = (numerator + stride - 1) // stride + 1
        if (output_length - 1) * stride >= input_shape.length + padding:
            output_length -= 1
    else:
        output_length = numerator // stride + 1
    if output_length <= 0:
        raise ValueError(
            "MaxPool1d output length must be positive; "
            "check input length, kernel_size, stride, padding, and dilation"
        )
    return TensorShape(
        channels=input_shape.channels,
        length=output_length,
        height=None,
        width=None,
    )