def get_dropout_summary(module):
    p = module.params.get(
        "p",
        0.5,
    )
    inplace = module.params.get(
        "inplace",
        False,
    )

    return (
        f"p：{p}；"
        f"inplace：{inplace}"
    )