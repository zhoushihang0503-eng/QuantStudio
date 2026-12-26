from core.shape_inference.tensor_shape import (
    TensorShape,
)

def _positive_integer(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(
            f"{name} must be a positive integer"
        )

    return value

def infer_input_output(
    module,
    input_shape,
):
    params = module.params

    output_format = params.get(
        "output_format",
        "sequence",
    )

    if output_format == "feature_vector":
        in_features = _positive_integer(
            params.get("in_features"),
            "Input layer in_features",
        )

        return TensorShape(
            channels=in_features,
            length=None,
        )

    if output_format == "sequence":
        in_channels = _positive_integer(
            params.get("in_channels"),
            "Input layer in_channels",
        )

        seq_len = _positive_integer(
            params.get("seq_len"),
            "Input layer seq_len",
        )

        return TensorShape(
            channels=in_channels,
            length=seq_len,
        )

    if output_format == "image":
        in_channels = _positive_integer(
            params.get("in_channels"),
            "Input layer in_channels",
        )

        height = _positive_integer(
            params.get("height"),
            "Input layer height",
        )

        width = _positive_integer(
            params.get("width"),
            "Input layer width",
        )

        return TensorShape(
            channels=in_channels,
            length=None,
            height=height,
            width=width,
        )

    raise ValueError(
        "Unsupported input layer output "
        f"format: {output_format}"
    )