def get_linear_summary(
    module,
    resolved_channels=None,
):
    params = module.params

    in_features = params.get(
        "in_features",
        "auto",
    )

    out_features = params.get(
        "out_features",
        "Not set",
    )

    bias = params.get(
        "bias",
        True,
    )

    if in_features == "auto":
        if resolved_channels is None:
            in_text = "Auto (unknown)"
        else:
            in_text = (
                f"{resolved_channels} (auto)"
            )
    else:
        in_text = str(in_features)

    return (
        f"in_features={in_text}, "
        f"out_features={out_features}, "
        f"bias={bias}"
    )