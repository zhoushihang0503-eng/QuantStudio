def get_dropout2d_summary(
    module,
    resolved_channels=None,
):
    params = module.params

    p = params.get(
        "p",
        0.5,
    )

    inplace = params.get(
        "inplace",
        False,
    )

    return (
        f"dropout={p}, "
        f"inplace={inplace}"
    )