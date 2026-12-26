from core.shape_inference.tensor_shape import TensorShape


def _get_extra_value(module, name, default):
    for item in module.params.get(
        "extra_params",
        [],
    ):
        if item.get("name") == name:
            return item.get("value", default)

    return default


def infer_lstm_output(module, input_shape):
    if input_shape is None:
        raise ValueError(
            "LSTM requires an input shape"
        )

    if input_shape.channels is None:
        raise ValueError(
            "LSTM requires known input features"
        )

    if input_shape.length is None:
        raise ValueError(
            "LSTM requires a known input sequence length"
        )

    if (
        input_shape.channels <= 0
        or input_shape.length <= 0
    ):
        raise ValueError(
            "LSTM requires positive input features "
            "and sequence length"
        )

    if (
        input_shape.height is not None
        or input_shape.width is not None
    ):
        raise ValueError(
            "LSTM requires sequence input, not image input"
        )

    input_size = module.params.get(
        "input_size",
        "auto",
    )

    if input_size != "auto":
        if input_size != input_shape.channels:
            raise ValueError(
                "Input feature mismatch: "
                f"the previous module outputs "
                f"{input_shape.channels}, "
                f"but LSTM input_size is {input_size}"
            )

    hidden_size = module.params.get(
        "hidden_size",
        64,
    )
    bidirectional = module.params.get(
        "bidirectional",
        False,
    )
    proj_size = _get_extra_value(
        module,
        "proj_size",
        0,
    )

    output_features = (
        proj_size
        if proj_size > 0
        else hidden_size
    )

    if bidirectional:
        output_features *= 2

    return TensorShape(
        channels=output_features,
        length=input_shape.length,
        height=None,
        width=None,
    )