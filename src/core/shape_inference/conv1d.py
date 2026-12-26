from core.shape_inference.tensor_shape import (
    TensorShape,
)

def _positive_integer(value, name):
    # bool is a subclass of int; reject it explicitly.
    if type(value) is not int or value <= 0:
        raise ValueError(
            f"{name} must be a positive integer"
        )

    return value

def _get_extra(module, name, default):
    for parameter in module.params.get(
        "extra_params",
        [],
    ):
        if parameter["name"] == name:
            return parameter["value"]

    return default

def infer_conv1d_output(
    module,
    input_shape,
):
    if input_shape is None:
        raise ValueError(
            "Conv1d requires an input shape"
        )

    input_channels = _positive_integer(
        input_shape.channels,
        "Conv1d input channel count",
    )
    input_length = _positive_integer(
        input_shape.length,
        "Conv1d input sequence length",
    )

    params = module.params

    configured_in_channels = params.get(
        "in_channels",
        "auto",
    )

    if configured_in_channels != "auto":
        configured_in_channels = (
            _positive_integer(
                configured_in_channels,
                "in_channels",
            )
        )

        if (
            configured_in_channels
            != input_channels
        ):
            raise ValueError(
                "Input channel mismatch: "
                f"previous module outputs "
                f"{input_channels}, but "
                "in_channels is set to "
                f"{configured_in_channels}"
            )

    out_channels = _positive_integer(
        params.get("out_channels"),
        "out_channels",
    )
    kernel_size = _positive_integer(
        params.get("kernel_size"),
        "kernel_size",
    )
    stride = _positive_integer(
        params.get("stride"),
        "stride",
    )

    dilation = _positive_integer(
        _get_extra(module, "dilation", 1),
        "dilation",
    )
    groups = _positive_integer(
        _get_extra(module, "groups", 1),
        "groups",
    )

    if input_channels % groups != 0:
        raise ValueError(
            f"Input channel count {input_channels} "
            f"must be divisible by "
            f"groups={groups}"
        )

    if out_channels % groups != 0:
        raise ValueError(
            f"Output channel count {out_channels} "
            f"must be divisible by "
            f"groups={groups}"
        )

    padding = params.get("padding")

    if padding == "same":
        if stride != 1:
            raise ValueError(
                "When padding='same', "
                "stride must be 1"
            )

        output_length = input_length

    else:
        if padding == "valid":
            padding_value = 0
        elif (
            type(padding) is int
            and padding >= 0
        ):
            padding_value = padding
        else:
            raise ValueError(
                "padding must be a non-negative "
                "integer, 'same', or 'valid'"
            )

        effective_kernel_size = (
            dilation * (kernel_size - 1) + 1
        )

        output_length = (
            (
                input_length
                + 2 * padding_value
                - effective_kernel_size
            )
            // stride
            + 1
        )

    if output_length < 1:
        raise ValueError(
            "Current convolution parameters "
            "produce an output length below 1: "
            f"input_length={input_length}, "
            f"kernel_size={kernel_size}, "
            f"stride={stride}, "
            f"padding={padding}, "
            f"dilation={dilation}"
        )

    return TensorShape(
        channels=out_channels,
        length=output_length,
    )