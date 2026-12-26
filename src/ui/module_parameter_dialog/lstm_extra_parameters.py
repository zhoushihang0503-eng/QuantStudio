COMMON_NAMES = {
    "input_size",
    "hidden_size",
    "num_layers",
    "dropout",
    "bidirectional",
}


def _boolean(name, text):
    mapping = {
        "true": True,
        "false": False,
    }

    value = mapping.get(text.lower())

    if value is None:
        raise ValueError(
            f"{name} must be True or False"
        )

    return value


def _non_negative_integer(name, text):
    try:
        value = int(text)
    except ValueError:
        raise ValueError(
            f"{name} must be a non-negative integer"
        ) from None

    if value < 0:
        raise ValueError(
            f"{name} must be a non-negative integer"
        )

    return value


PARSERS = {
    "bias": _boolean,
    "batch_first": _boolean,
    "proj_size": _non_negative_integer,
}


def parse_extra_parameters(
    rows,
    common_parameters,
    previous_output_channels=None,
):
    result = []
    parsed = {}

    for row in rows:
        name = row["name"].strip()
        text = row["value"].strip()

        if not name:
            raise ValueError(
                "Extra parameter name cannot be empty; "
                "delete unnecessary empty rows"
            )

        if name in COMMON_NAMES:
            raise ValueError(
                f"{name} is already set in the common parameters"
            )

        if name in parsed:
            raise ValueError(
                f"Duplicate extra parameter: {name}"
            )

        parser = PARSERS.get(name)

        if parser is None:
            raise ValueError(
                f"Extra parameter is not currently supported: {name}; "
                "available parameters are bias, batch_first, "
                "and proj_size"
            )

        if not text:
            raise ValueError(
                f"The value of {name} cannot be empty"
            )

        value = parser(name, text)
        parsed[name] = value

        result.append(
            {
                "name": name,
                "value": value,
            }
        )

    proj_size = parsed.get("proj_size", 0)
    hidden_size = common_parameters[
        "hidden_size"
    ]

    if proj_size >= hidden_size:
        raise ValueError(
            "proj_size must be 0 or less than hidden_size"
        )

    return result