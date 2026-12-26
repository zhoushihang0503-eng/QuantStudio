import torch.nn as nn



def build_layer_norm(module, input_shape):
    if input_shape is None or input_shape.channels is None:
        raise ValueError(
            "LayerNorm requires a known input shape"
        )

    params = module.params

    normalized_shape = params.get(
        "normalized_shape",
        "auto",
    )

    if normalized_shape == "auto":
        is_feature_vector = (
            input_shape.height is None
            and input_shape.width is None
            and (input_shape.length is None
                 or input_shape.length == 1)
        )

        if is_feature_vector:
            normalized_shape = (input_shape.channels,)
        elif input_shape.length is not None:
            normalized_shape = (
                input_shape.channels,
                input_shape.length,
            )
        elif (
            input_shape.height is not None
            and input_shape.width is not None
        ):
            normalized_shape = (
                input_shape.channels,
                input_shape.height,
                input_shape.width,
            )
        else:
            normalized_shape = (input_shape.channels,)

    if isinstance(normalized_shape, int):
        normalized_shape = (normalized_shape,)

    return nn.LayerNorm(
        normalized_shape=normalized_shape,
        eps=params.get("eps", 1e-5),
        elementwise_affine=params.get(
            "elementwise_affine",
            True,
        ),
    )