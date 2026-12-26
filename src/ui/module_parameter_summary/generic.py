def get_generic_summary(module):
    value = module.params.get(
        "value",
        "Not set",
    )

    return str(value)