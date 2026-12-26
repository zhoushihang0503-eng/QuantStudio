def require_param(module, name, label):
    value = module.params.get(name)

    if value is None:
        raise ValueError(
            f"{label} 缺少参数 {name}"
        )

    return value


def get_extra_params(module):
    result = {}

    for item in module.params.get(
        "extra_params",
        [],
    ):
        result[item["name"]] = item["value"]

    return result