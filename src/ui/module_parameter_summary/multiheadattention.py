def get_multiheadattention_summary(
    module,
    resolved_channels=None,
):
    params = module.params

    embed_dim = params.get(
        "embed_dim",
        "auto",
    )

    num_heads = params.get(
        "num_heads",
        8,
    )

    dropout = params.get(
        "dropout",
        0.0,
    )

    bias = params.get(
        "bias",
        True,
    )

    if embed_dim == "auto":
        if resolved_channels is None:
            embed_text = "Auto (unknown)"
        else:
            embed_text = (
                f"{resolved_channels} (auto)"
            )
    else:
        embed_text = str(embed_dim)

    return (
        f"embed_dim={embed_text}, "
        f"num_heads={num_heads}, "
        f"dropout={dropout}, "
        f"bias={bias}"
    )