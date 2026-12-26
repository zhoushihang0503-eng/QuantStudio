from core.shape_inference.tensor_shape import (
    TensorShape,
)

def infer_layer_norm_output(module, input_shape):
    if input_shape is None:
        raise ValueError(
            "LayerNorm requires an input shape"
        )

    if input_shape.channels is None:
        raise ValueError(
            "LayerNorm requires a known input "
            "channel count"
        )

    normalized_shape = (
        module.params.get(
            "normalized_shape",
            "auto",
        )
    )

    if normalized_shape == "auto":
        normalized_shape = (
            input_shape.channels
        )
    else:
        if not isinstance(
            normalized_shape,
            int,
        ):
            raise ValueError(
                "normalized_shape must be "
                "'auto' or a positive integer"
            )

        if normalized_shape <= 0:
            raise ValueError(
                "normalized_shape must be a "
                "positive integer"
            )

        if normalized_shape != (
            input_shape.channels
        ):
            raise ValueError(
                "normalized_shape must equal "
                "the input channel count"
            )

    return TensorShape(
        channels=input_shape.channels,
        length=input_shape.length,
        height=input_shape.height,
        width=input_shape.width,
    )