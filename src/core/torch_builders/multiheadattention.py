import torch.nn as nn



def build_multiheadattention(module, input_shape):
    if input_shape is None or input_shape.channels is None:
        raise ValueError(
            "MultiheadAttention requires a "
            "known input channel count"
        )

    params = module.params

    embed_dim = params.get("embed_dim", "auto")

    if embed_dim == "auto":
        embed_dim = input_shape.channels
    elif embed_dim != input_shape.channels:
        raise ValueError(
            "embed_dim does not match the "
            "previous module's output channel "
            f"count: {embed_dim} != "
            f"{input_shape.channels}"
        )

    return nn.MultiheadAttention(
        embed_dim=embed_dim,
        num_heads=params.get("num_heads", 8),
        dropout=params.get("dropout", 0.0),
        bias=params.get("bias", True),
        batch_first=False,
    )