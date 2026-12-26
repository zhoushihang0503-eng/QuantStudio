AUTO_VALUES = {"", "auto", "auto-infer", "automatic"}


def parse_padding(text):
    text = text.strip().lower()
    if text in {"same", "valid"}:
        return text
    try:
        value = int(text)
    except ValueError:
        raise ValueError(
            "padding must be a non-negative integer, same, or valid"
        ) from None
    if value < 0:
        raise ValueError(
            "padding must be a non-negative integer, same, or valid"
        )
    return value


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


def validate_conv2d_parameters(dialog, previous_output_channels=None):
    values = dialog.get_parameters()
    try:
        in_channels = values["in_channels"].strip().lower()
        if in_channels not in AUTO_VALUES:
            _positive_integer("in_channels", in_channels)
        _positive_integer("out_channels", values["out_channels"])
        _positive_integer("kernel_size", values["kernel_size"])
        stride = _positive_integer("stride", values["stride"])
        padding = parse_padding(values["padding"])
        if padding == "same" and stride != 1:
            raise ValueError(
                "When padding='same', stride must be 1"
            )
    except ValueError as error:
        dialog.show_error(str(error))
        return False
    dialog.show_message("")
    return True