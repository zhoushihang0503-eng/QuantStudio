COMMON_NAMES = {
    "in_channels",
    "out_channels",
    "kernel_size",
    "stride",
    "padding",
}

def _positive_integer(name, text):
    try:
        value = int(text)
    except ValueError:
        raise ValueError(
            f"{name} must be a positive integer"
        ) from None

    if value <= 0:
        raise ValueError(
            f"{name} must be a positive integer"
        )

    return value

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

def _padding_mode(name, text):
    # Accept reflect, 'reflect', and "reflect".
    if (
        len(text) >= 2
        and text[0] in {"'", '"'}
        and text[-1] == text[0]
    ):
        text = text[1:-1]

    if text not in {
        "zeros",
        "reflect",
        "replicate",
        "circular",
    }:
        raise ValueError(
            "padding_mode must be zeros, reflect, "
            "replicate, or circular"
        )

    return text

PARSERS = {
    "dilation": _positive_integer,
    "groups": _positive_integer,
    "bias": _boolean,
    "padding_mode": _padding_mode,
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
                "available parameters are dilation, groups, "
                "bias, and padding_mode"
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

    groups = parsed.get("groups", 1)

    out_channels = common_parameters[
        "out_channels"
    ]

    if out_channels % groups != 0:
        raise ValueError(
            "out_channels must be divisible by groups"
        )

    in_channels = common_parameters[
        "in_channels"
    ]

    if in_channels == "auto":
        in_channels = previous_output_channels

    if (
        in_channels is not None
        and in_channels % groups != 0
    ):
        raise ValueError(
            "in_channels must be divisible by groups"
        )

    return result