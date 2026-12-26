def parse_positive_integer(
    text,
    field_name,
    show_error,
):
    try:
        value = int(text)
    except ValueError:
        show_error(
            f"{field_name} must be an integer"
        )
        return None

    if value <= 0:
        show_error(
            f"{field_name} must be a positive integer"
        )
        return None

    return value