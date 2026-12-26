from core.shape_inference.tensor_shape import TensorShape

def _positive_integer(value):
    if isinstance(value, bool):
        raise ValueError("Must be a positive integer")

    if not isinstance(value, int):
        raise ValueError("Must be a positive integer")

    if value <= 0:
        raise ValueError("Must be a positive integer")

    return value

def infer_linear_output(module, input_shape):
    if input_shape is None:
        raise ValueError(
            "Linear requires an input shape"
        )

    if (
        input_shape.height is not None
        or input_shape.width is not None
    ):
        raise ValueError(
            "Linear requires a flattened "
            "feature vector; place a "
            "Flatten module before it"
        )

    if input_shape.length is not None:
        if input_shape.length != 1:
            raise ValueError(
                "Linear requires a flattened "
                "feature vector; place a "
                "Flatten module before it"
            )

    params = module.params
    in_features = params.get("in_features", "auto")
    out_features = params.get("out_features")
    bias = params.get("bias", True)

    if out_features is None:
        raise ValueError(
            "out_features must be set"
        )

    out_features = _positive_integer(out_features)

    if in_features == "auto":
        if input_shape.channels is None:
            raise ValueError(
                "Auto in_features requires a "
                "known input channel count"
            )

        in_features = input_shape.channels
    else:
        in_features = _positive_integer(in_features)

        if input_shape.channels != in_features:
            raise ValueError(
                "Input channel count does not "
                "match the Linear layer's "
                "in_features"
            )

    return TensorShape(
        channels=out_features,
        length=1,
    )