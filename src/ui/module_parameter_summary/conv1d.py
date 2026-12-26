def get_conv1d_summary(
    module,
    resolved_in_channels=None,
):
    params = module.params

    defaults = {
        "in_channels": "auto",
        "out_channels": 32,
        "kernel_size": 3,
        "stride": 1,
        "padding": "same",
    }

    parts = []

    for name, default in defaults.items():
        value = params.get(name, default)

        if (
            name == "in_channels"
            and value == "auto"
        ):
            if resolved_in_channels is None:
                text = "Pending inference (auto)"
            else:
                text = (
                    f"{resolved_in_channels}"
                    " (auto)"
                )
        else:
            text = repr(value)

        parts.append(f"{name}={text}")

    for parameter in params.get(
        "extra_params",
        [],
    ):
        name = parameter["name"]
        value = parameter["value"]

        parts.append(
            f"{name}={value!r}"
        )

    return "; ".join(parts)