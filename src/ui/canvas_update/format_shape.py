from core.module_registry import (
    get_module_definition,
    get_module_type_by_display_name,
)


CONTENT_BASED_DISPLAYS = {"auto", "dynamic", "same"}


def _text(value):
    return value if value is not None else "?"


def format_shape(shape, module=None):
    if shape is None:
        return "待推断"

    shape_display = "auto"
    module_type = None

    if module is not None:
        try:
            module_type = get_module_type_by_display_name(
                module.name
            )
            definition = get_module_definition(module_type)
            shape_display = definition.get("shape_display")
        except ValueError:
            shape_display = "auto"

        if module_type == "Input":
            shape_display = module.params.get(
                "output_format",
                "sequence",
            )

    channels = _text(shape.channels)

    if shape_display == "feature_vector":
        if shape.length is None:
            return f"{channels} × 1"

    if shape_display in CONTENT_BASED_DISPLAYS:
        if (
            shape.height is not None
            and shape.width is not None
        ):
            return (
                f"{channels} × "
                f"{shape.height} × "
                f"{shape.width}"
            )

        if shape.length is not None:
            return f"{channels} × {shape.length}"

        return f"{channels} × 1"

    if shape_display == "image":
        return (
            f"{channels} × "
            f"{_text(shape.height)} × "
            f"{_text(shape.width)}"
        )

    return f"{channels} × {_text(shape.length)}"