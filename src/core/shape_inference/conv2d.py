from core.shape_inference.tensor_shape import (
    TensorShape,
)

def _get_output_size(
    input_size,
    kernel_size,
    stride,
    padding,
    dilation,
):
    if padding == "same":
        return input_size

    if padding == "valid":
        padding_value = 0
    else:
        padding_value = padding

    effective_kernel_size = (
        dilation
        * (kernel_size - 1)
        + 1
    )

    output_size = (
        input_size
        + 2 * padding_value
        - effective_kernel_size
    ) // stride + 1

    if output_size <= 0:
        raise ValueError(
            "Conv2d output size must be positive"
        )

    return output_size

def infer_conv2d_output(module, input_shape):
    if input_shape is None:
        raise ValueError(
            "Conv2d requires an input shape"
        )

    if input_shape.channels is None:
        raise ValueError(
            "Conv2d requires known input channels"
        )

    if input_shape.height is None:
        raise ValueError(
            "Conv2d requires known input height"
        )

    if input_shape.width is None:
        raise ValueError(
            "Conv2d requires known input width"
        )

    in_channels = (
        module.params.get(
            "in_channels",
            "auto",
        )
    )

    if in_channels == "auto":
        in_channels = (
            input_shape.channels
        )

    if in_channels != (
        input_shape.channels
    ):
        raise ValueError(
            "Input channel mismatch: the previous module outputs "
            + str(input_shape.channels)
            + ", but the current setting is "
            + str(in_channels)
        )

    out_channels = (
        module.params.get(
            "out_channels",
            32,
        )
    )

    kernel_size = (
        module.params.get(
            "kernel_size",
            3,
        )
    )

    stride = (
        module.params.get(
            "stride",
            1,
        )
    )

    padding = (
        module.params.get(
            "padding",
            "same",
        )
    )

    dilation = (
        module.params.get(
            "dilation",
            1,
        )
    )

    if (
        padding == "same"
        and stride != 1
    ):
        raise ValueError(
            "When padding='same', stride must be 1"
        )

    output_height = _get_output_size(
        input_shape.height,
        kernel_size,
        stride,
        padding,
        dilation,
    )

    output_width = _get_output_size(
        input_shape.width,
        kernel_size,
        stride,
        padding,
        dilation,
    )

    return TensorShape(
        channels=out_channels,
        length=input_shape.length,
        height=output_height,
        width=output_width,
    )