from ui.module_parameter_dialog.validators import (
    parse_positive_integer,
)

AUTO_VALUES = {"", "Auto-infer", "auto"}

def parse_padding(text):
    text = text.strip()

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

def validate_conv1d_parameters(
    dialog,
    previous_output_channels=None,
):
    values = dialog.get_parameters()

    in_channels_text = values["in_channels"]

    previous = (
        dialog.previous_output_channels
    )

    if in_channels_text in AUTO_VALUES:
        if previous is None:
            dialog.show_error(
                "Cannot automatically match input channels: "
                "the previous module does not provide output channels"
            )
            return False
    else:
        in_channels = parse_positive_integer(
            in_channels_text,
            "in_channels",
            dialog.show_error,
        )

        if in_channels is None:
            return False

        if (
            previous is not None
            and in_channels != previous
        ):
            dialog.show_error(
                "Input channel mismatch: "
                f"the previous module outputs {previous}, "
                f"but the current setting is {in_channels}"
            )
            return False

    for name in (
        "out_channels",
        "kernel_size",
        "stride",
    ):
        if parse_positive_integer(
            values[name],
            name,
            dialog.show_error,
        ) is None:
            return False

    try:
        padding = parse_padding(
            values["padding"]
        )
    except ValueError as error:
        dialog.show_error(str(error))
        return False

    if (
        padding == "same"
        and int(values["stride"]) != 1
    ):
        dialog.show_error(
            "When padding='same', stride must be 1"
        )
        return False

    return True