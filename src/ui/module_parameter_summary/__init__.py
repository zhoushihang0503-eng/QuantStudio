from core.module_registry import (
    get_module_capability,
    get_module_type_by_display_name,
    has_module_capability,
    is_module_implemented,
)

def get_module_summary(
    module,
    resolved_channels=None,
):
    module_type = get_module_type_by_display_name(
        module.name
    )

    if not is_module_implemented(
        module_type
    ):
        return "Module not implemented"

    if not has_module_capability(
        module_type,
        "parameter_summary",
    ):
        return "Parameters: awaiting configuration"

    summary_function = get_module_capability(
        module_type,
        "parameter_summary",
    )

    summary = summary_function(
        module,
        resolved_channels=resolved_channels,
    )

    if not summary:
        return "Parameters: awaiting configuration"

    return summary

def get_conv1d_summary(
    module,
    resolved_channels=None,
):
    params = module.params

    defaults = {
        "in_channels": "auto",
        "out_channels": 32,
        "kernel_size": 3,
        "stride": 1,
        "padding": "same",
    }

    parts = []

    for name, default in defaults.items():
        value = params.get(name, default)

        if (
            name == "in_channels"
            and value == "auto"
        ):
            if resolved_channels is None:
                text = "Pending (auto)"
            else:
                text = (
                    f"{resolved_channels}"
                    " (auto)"
                )
        else:
            text = repr(value)

        parts.append(f"{name}={text}")

    for parameter in params.get(
        "extra_params",
        [],
    ):
        name = parameter["name"]
        value = parameter["value"]

        parts.append(
            f"{name}={value!r}"
        )

    return "; ".join(parts)

def get_batchnorm1d_summary(
    module,
    resolved_channels=None,
):
    params = module.params

    num_features = params.get(
        "num_features",
        "auto",
    )

    if num_features == "auto":
        if resolved_channels is None:
            features_text = "Auto (pending)"
        else:
            features_text = (
                f"{resolved_channels} (auto)"
            )
    else:
        features_text = str(num_features)

    parts = [
        f"num_features: {features_text}",
        f"eps: {params.get('eps', 0.00001)}",
        f"momentum: {params.get('momentum', 0.1)}",
        f"affine: {params.get('affine', True)}",
        "track_running_stats: "
        f"{params.get('track_running_stats', True)}",
        f"bias: {params.get('bias', True)}",
    ]

    return "; ".join(parts)

def get_relu_summary(
    module,
    resolved_channels=None,
):
    inplace = module.params.get(
        "inplace",
        False,
    )

    return f"inplace: {inplace}"

def get_dropout_summary(
    module,
    resolved_channels=None,
):
    p = module.params.get(
        "p",
        0.5,
    )
    inplace = module.params.get(
        "inplace",
        False,
    )

    return (
        f"p: {p}; "
        f"inplace: {inplace}"
    )

def get_input_summary(
    module,
    resolved_channels=None,
):
    params = module.params

    output_format = params.get(
        "output_format",
        "sequence",
    )

    if output_format == "feature_vector":
        in_features = params.get(
            "in_features",
            "Not set",
        )

        return (
            "Output format: feature vector, "
            f"input features: {in_features}"
        )

    if output_format == "sequence":
        in_channels = params.get(
            "in_channels",
            "Not set",
        )

        seq_len = params.get(
            "seq_len",
            "Not set",
        )

        return (
            "Output format: sequence, "
            f"input channels: {in_channels}, "
            f"sequence length: {seq_len}"
        )

    if output_format == "image":
        in_channels = params.get(
            "in_channels",
            "Not set",
        )

        height = params.get(
            "height",
            "Not set",
        )

        width = params.get(
            "width",
            "Not set",
        )

        return (
            "Output format: image, "
            f"input channels: {in_channels}, "
            f"height: {height}, "
            f"width: {width}"
        )

    return (
        f"Output format: {output_format}"
    )