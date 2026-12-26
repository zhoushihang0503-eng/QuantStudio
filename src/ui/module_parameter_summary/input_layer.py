def get_input_layer_summary(module):
    params = module.params

    in_channels = params.get(
        "in_channels",
        "Not set",
    )
    seq_len = params.get(
        "seq_len",
        "Not set",
    )

    return (
        f"in_channels={in_channels!r}; "
        f"seq_len={seq_len!r}"
    )