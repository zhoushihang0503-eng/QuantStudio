from core.shape_inference.tensor_shape import (
    TensorShape,
)

def infer_mseloss_output(module, input_shape):
    if input_shape is None:
        raise ValueError(
            "MSELoss requires an input shape"
        )

    return TensorShape(
        channels=1,
        length=None,
    )