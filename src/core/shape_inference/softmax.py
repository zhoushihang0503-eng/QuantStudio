from core.shape_inference.tensor_shape import (
    TensorShape,
)


def infer_softmax_output(module, input_shape):
    if input_shape is None:
        raise ValueError("Softmax requires an input shape")

    dim = module.params.get("dim", 0)

    if type(dim) is not int:
        raise ValueError("dim must be an integer")

    available_dims = 3 if input_shape.height is not None else 2

    if not -available_dims <= dim < available_dims:
        raise ValueError(
            "dim exceeds the available dimensions of the current input shape"
        )

    return TensorShape(
        channels=input_shape.channels,
        length=input_shape.length,
        height=input_shape.height,
        width=input_shape.width,
    )