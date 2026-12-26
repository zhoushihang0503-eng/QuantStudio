from core.shape_inference.tensor_shape import (
    TensorShape,
)

def infer_l1loss_output(module, input_shape):
    if input_shape is None:
        raise ValueError(
            "L1Loss requires an input shape"
        )

    return TensorShape(
        channels=1,
        length=None,
    )