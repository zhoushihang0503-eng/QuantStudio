def _format_value(value):
    if isinstance(value, (tuple, list)):
        return "(" + ", ".join(str(item) for item in value) + ")"
    return str(value)


def get_maxpool2d_summary(module, resolved_channels=None):
    params = module.params
    kernel_size = _format_value(params.get("kernel_size", 2))
    stride = params.get("stride", None)
    if stride is None or str(stride).strip().lower() in {"", "none"}:
        stride_text = f"{kernel_size} (auto)"
    else:
        stride_text = _format_value(stride)
    return (
        f"kernel_size={kernel_size}, "
        f"stride={stride_text}, "
        f"padding={_format_value(params.get('padding', 0))}, "
        f"dilation={_format_value(params.get('dilation', 1))}, "
        f"return_indices={params.get('return_indices', False)}, "
        f"ceil_mode={params.get('ceil_mode', False)}"
    )