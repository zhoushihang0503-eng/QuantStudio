def get_maxpool1d_summary(module, resolved_channels=None):
    params = module.params
    kernel_size = params.get("kernel_size", 2)
    stride = params.get("stride", None)
    if stride is None or str(stride).strip().lower() in {"", "none"}:
        stride_text = f"{kernel_size} (auto)"
    else:
        stride_text = str(stride)
    return (
        f"kernel_size={kernel_size}, "
        f"stride={stride_text}, "
        f"padding={params.get('padding', 0)}, "
        f"dilation={params.get('dilation', 1)}, "
        f"return_indices={params.get('return_indices', False)}, "
        f"ceil_mode={params.get('ceil_mode', False)}"
    )