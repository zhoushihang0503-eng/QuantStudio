from core.shape_inference.tensor_shape import TensorShape


def infer_adaptiveavgpool1d_output(module, input_shape):
    if input_shape is None:
        raise ValueError(
            "AdaptiveAvgPool1d requires an input shape"
        )
    if input_shape.channels is None:
        raise ValueError(
            "AdaptiveAvgPool1d requires known input channels"
        )
    if input_shape.length is None:
        raise ValueError(
            "AdaptiveAvgPool1d requires a known input sequence length"
        )
    if input_shape.channels <= 0 or input_shape.length <= 0:
        raise ValueError(
            "AdaptiveAvgPool1d requires positive channels and sequence length"
        )
    if input_shape.height is not None or input_shape.width is not None:
        raise ValueError(
            "AdaptiveAvgPool1d requires sequence input, not image input"
        )
    output_size_value = module.params.get("output_size", 1)
    try:
        output_size = int(str(output_size_value).strip())
    except ValueError:
        raise ValueError(
            "AdaptiveAvgPool1d output_size must be a positive integer"
        ) from None
    if output_size <= 0:
        raise ValueError(
            "AdaptiveAvgPool1d output_size must be a positive integer"
        )
    return TensorShape(
        channels=input_shape.channels,
        length=output_size,
        height=None,
        width=None,
    )