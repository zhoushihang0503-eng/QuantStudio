import torch.nn as nn



def _get_extra_value(module, name, default):
    for item in module.params.get(
        "extra_params",
        [],
    ):
        if item.get("name") == name:
            return item.get("value", default)

    return default

def build_lstm(module, input_shape):
    if input_shape is None or input_shape.channels is None:
        raise ValueError(
            "LSTM requires a known input channel count"
        )

    params = module.params

    input_size = params.get("input_size", "auto")

    if input_size == "auto":
        input_size = input_shape.channels
    elif input_size != input_shape.channels:
        raise ValueError(
            "input_size does not match the "
            "previous module's output channel "
            f"count: {input_size} != "
            f"{input_shape.channels}"
        )

    return nn.LSTM(
        input_size=input_size,
        hidden_size=params.get("hidden_size", 64),
        num_layers=params.get("num_layers", 1),
        bias=_get_extra_value(module, "bias", True),
        batch_first=False,
        dropout=params.get("dropout", 0.0),
        bidirectional=params.get(
            "bidirectional",
            False,
        ),
        proj_size=_get_extra_value(
            module,
            "proj_size",
            0,
        ),
    )