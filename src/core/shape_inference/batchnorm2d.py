from core.shape_inference.tensor_shape import TensorShape


def infer_batchnorm2d_output(module, input_shape):
    if input_shape is None:
        raise ValueError(
            "BatchNorm2d requires an input shape"
        )
    if input_shape.channels is None:
        raise ValueError(
            "BatchNorm2d requires known input channels"
        )
    if input_shape.height is None:
        raise ValueError(
            "BatchNorm2d requires known input height"
        )
    if input_shape.width is None:
        raise ValueError(
            "BatchNorm2d requires known input width"
        )
    if (
        input_shape.channels <= 0
        or input_shape.height <= 0
        or input_shape.width <= 0
    ):
        raise ValueError(
            "BatchNorm2d requires positive channels, height, and width"
        )
    num_features = module.params.get("num_features", "auto")
    text = str(num_features).strip().lower()
    if text in {"", "auto", "auto-infer", "automatic"}:
        num_features = input_shape.channels
    else:
        try:
            num_features = int(text)
        except ValueError:
            raise ValueError(
                "BatchNorm2d num_features must be auto or a positive integer"
            ) from None
        if num_features <= 0:
            raise ValueError(
                "BatchNorm2d num_features must be a positive integer"
            )
    if num_features != input_shape.channels:
        raise ValueError(
            "Input channel mismatch: the previous module outputs "
            f"{input_shape.channels}, but num_features is {num_features}"
        )
    return TensorShape(
        channels=input_shape.channels,
        length=input_shape.length,
        height=input_shape.height,
        width=input_shape.width,
    )