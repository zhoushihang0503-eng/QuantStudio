from core.shape_inference.tensor_shape import (
    TensorShape,
)

def infer_flatten_output(module, input_shape):
    if input_shape is None:
        raise ValueError(
            "Flatten requires an input shape"
        )

    if input_shape.channels is None:
        raise ValueError(
            "Flatten requires a known input "
            "channel count"
        )

    has_sequence = (
        input_shape.length is not None
        and input_shape.height is None
        and input_shape.width is None
    )

    has_image = (
        input_shape.height is not None
        and input_shape.width is not None
        and input_shape.length is None
    )

    if has_sequence:
        total_features = (
            input_shape.channels
            * input_shape.length
        )

        return TensorShape(
            channels=total_features,
            length=1,
        )

    if has_image:
        total_features = (
            input_shape.channels
            * input_shape.height
            * input_shape.width
        )

        return TensorShape(
            channels=total_features,
            length=1,
        )

    raise ValueError(
        "Flatten requires a sequence shape "
        "or an image shape"
    )