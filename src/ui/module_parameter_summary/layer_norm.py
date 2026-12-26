def get_layer_norm_summary(
    module,
    resolved_channels=None,
):
    normalized_shape = (
        module.params.get(
            "normalized_shape",
            "auto",
        )
    )

    if normalized_shape == "auto":
        if resolved_channels is not None:
            normalized_shape = (
                resolved_channels
            )
        else:
            normalized_shape = (
                "Automatic channel count"
            )

    eps = module.params.get(
        "eps",
        1e-5,
    )

    affine = module.params.get(
        "elementwise_affine",
        True,
    )

    return (
        f"normalized_shape={normalized_shape}, "
        f"eps={eps}, "
        f"affine={affine}"
    )
