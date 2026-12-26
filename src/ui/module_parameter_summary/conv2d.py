def get_conv2d_summary(
    module,
    resolved_channels=None,
):
    in_channels = (
        module.params.get(
            "in_channels",
            "auto",
        )
    )

    if in_channels == "auto":
        if resolved_channels is not None:
            in_channels = (
                resolved_channels
            )
        else:
            in_channels = (
                "Automatic channel count"
            )

    out_channels = (
        module.params.get(
            "out_channels",
            32,
        )
    )

    kernel_size = (
        module.params.get(
            "kernel_size",
            3,
        )
    )

    stride = (
        module.params.get(
            "stride",
            1,
        )
    )

    padding = (
        module.params.get(
            "padding",
            "same",
        )
    )

    dilation = (
        module.params.get(
            "dilation",
            1,
        )
    )

    groups = (
        module.params.get(
            "groups",
            1,
        )
    )

    bias = (
        module.params.get(
            "bias",
            True,
        )
    )

    padding_mode = (
        module.params.get(
            "padding_mode",
            "zeros",
        )
    )

    return (
        f"in_channels={in_channels}, "
        f"out_channels={out_channels}, "
        f"kernel_size={kernel_size}, "
        f"stride={stride}, "
        f"padding={padding}, "
        f"dilation={dilation}, "
        f"groups={groups}, "
        f"bias={bias}, "
        f"padding_mode={padding_mode}"
    )