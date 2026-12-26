from core.shape_inference.tensor_shape import (
    TensorShape,
)

def infer_dropout2d_output(module, input_shape):
    if input_shape is None:
        raise ValueError(
            "Dropout2d requires an input shape"
        )

    return TensorShape(
        channels=input_shape.channels,
        length=input_shape.length,
        height=input_shape.height,
        width=input_shape.width,
    )