from core.shape_inference.tensor_shape import (
    TensorShape,
)

def _positive_integer(value):
    if isinstance(value, bool):
        raise ValueError(
            "Must be a positive integer"
        )

    if not isinstance(value, int):
        raise ValueError(
            "Must be a positive integer"
        )

    if value <= 0:
        raise ValueError(
            "Must be a positive integer"
        )

    return value

def infer_multiheadattention_output(
    module,
    input_shape,
):
    if input_shape is None:
        raise ValueError(
            "MultiheadAttention requires "
            "an input shape"
        )

    if input_shape.channels is None:
        raise ValueError(
            "MultiheadAttention requires a "
            "known input channel count"
        )

    if input_shape.length is None:
        raise ValueError(
            "MultiheadAttention requires a "
            "known sequence length"
        )

    params = module.params

    embed_dim = params.get(
        "embed_dim",
        "auto",
    )

    num_heads = params.get(
        "num_heads",
        8,
    )

    if embed_dim == "auto":
        embed_dim = (
            input_shape.channels
        )
    else:
        embed_dim = _positive_integer(
            embed_dim
        )

        if (
            input_shape.channels
            != embed_dim
        ):
            raise ValueError(
                "Input channel count does "
                "not match embed_dim"
            )

    num_heads = _positive_integer(
        num_heads
    )

    if embed_dim % num_heads != 0:
        raise ValueError(
            "embed_dim must be divisible "
            "by num_heads"
        )

    return TensorShape(
        channels=embed_dim,
        length=input_shape.length,
    )