def get_relu_summary(module):
    inplace = module.params.get(
        "inplace",
        False,
    )

    return f"inplace：{inplace}"