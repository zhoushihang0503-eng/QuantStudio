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

def infer_batchnorm1d_output(
    module,
    input_shape,
):
    if input_shape is None:
        raise ValueError(
            "BatchNorm1d requires an input shape"
        )

    channels = _positive_integer(
        input_shape.channels,
        "BatchNorm1d input channel count",
    )
    length = _positive_integer(
        input_shape.length,
        "BatchNorm1d input sequence length",
    )

    num_features = module.params.get(
        "num_features",
        "auto",
    )

    if num_features != "auto":
        num_features = _positive_integer(
            num_features,
            "num_features",
        )

        if num_features != channels:
            raise ValueError(
                "num_features does not match "
                "the previous module's output "
                f"channel count: "
                f"{num_features} != {channels}"
            )

    return TensorShape(
        channels=channels,
        length=length,
    )