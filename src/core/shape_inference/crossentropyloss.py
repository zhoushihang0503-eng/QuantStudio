from core.shape_inference.tensor_shape import (
    TensorShape,
)

def infer_crossentropyloss_output(module, input_shape):
    if input_shape is None:
        raise ValueError(
            "CrossEntropyLoss requires an "
            "input shape"
        )

    if input_shape.channels is None:
        raise ValueError(
            "CrossEntropyLoss requires a "
            "known input feature size"
        )

    if (
        input_shape.height is not None
        or input_shape.width is not None
        or (input_shape.length is not None
            and input_shape.length != 1)
    ):
        raise ValueError(
            "CrossEntropyLoss expects a "
            "flattened feature vector as "
            "input (typically produced by "
            "Flatten followed by Linear)"
        )

    num_classes = module.params.get(
        "num_classes",
        "auto",
    )

    if num_classes != "auto":
        if (
            type(num_classes) is not int
            or num_classes <= 0
        ):
            raise ValueError(
                "num_classes must be a "
                "positive integer or 'auto'"
            )

        if num_classes != input_shape.channels:
            raise ValueError(
                "num_classes does not match "
                "the out_features of the "
                "last Linear layer: "
                f"{num_classes} != "
                f"{input_shape.channels}"
            )

    return TensorShape(
        channels=1,
        length=None,
    )