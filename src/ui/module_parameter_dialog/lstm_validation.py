from ui.module_parameter_dialog.validators import (
    parse_positive_integer,
)


AUTO_VALUES = {"", "Auto-infer", "auto"}


def _parse_dropout(text):
    try:
        value = float(text)
    except ValueError:
        raise ValueError(
            "dropout must be a number between 0 and 1"
        ) from None

    if value < 0 or value >= 1:
        raise ValueError(
            "dropout must be a number between 0 and 1"
        )

    return value


def validate_lstm_parameters(
    dialog,
    previous_output_channels=None,
):
    values = dialog.get_parameters()

    input_size_text = values["input_size"]
    previous = (
        dialog.previous_output_channels
    )

    if input_size_text in AUTO_VALUES:
        if previous is None:
            dialog.show_error(
                "Cannot automatically match input features: "
                "the previous module does not provide output features"
            )
            return False
    else:
        input_size = parse_positive_integer(
            input_size_text,
            "input_size",
            dialog.show_error,
        )

        if input_size is None:
            return False

        if (
            previous is not None
            and input_size != previous
        ):
            dialog.show_error(
                "Input feature mismatch: "
                f"the previous module outputs {previous}, "
                f"but the current setting is {input_size}"
            )
            return False

    if parse_positive_integer(
        values["hidden_size"],
        "hidden_size",
        dialog.show_error,
    ) is None:
        return False

    if parse_positive_integer(
        values["num_layers"],
        "num_layers",
        dialog.show_error,
    ) is None:
        return False

    try:
        dropout = _parse_dropout(
            values["dropout"]
        )
    except ValueError as error:
        dialog.show_error(str(error))
        return False

    if values["bidirectional"] not in {
        "True",
        "False",
    }:
        dialog.show_error(
            "bidirectional must be True or False"
        )
        return False

    try:
        dialog.get_typed_parameters(
            previous_output_channels
        )
    except ValueError as error:
        dialog.show_error(str(error))
        return False

    num_layers = int(values["num_layers"])

    if num_layers == 1 and dropout > 0:
        dialog.show_message(
            "Note: dropout has no effect when num_layers=1"
        )

    return True