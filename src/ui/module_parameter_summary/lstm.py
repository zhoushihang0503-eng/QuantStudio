def get_lstm_summary(module, resolved_channels=None):
    hidden_size = module.params.get(
        "hidden_size",
        64,
    )
    num_layers = module.params.get(
        "num_layers",
        1,
    )
    bidirectional = module.params.get(
        "bidirectional",
        False,
    )

    proj_size = 0

    for item in module.params.get(
        "extra_params",
        [],
    ):
        if item.get("name") == "proj_size":
            proj_size = item.get("value", 0)

    feature_size = (
        proj_size
        if proj_size > 0
        else hidden_size
    )

    if bidirectional:
        feature_size *= 2

    return (
        f"hidden_size={hidden_size}, "
        f"layers={num_layers}, "
        f"output_features={feature_size}"
    )