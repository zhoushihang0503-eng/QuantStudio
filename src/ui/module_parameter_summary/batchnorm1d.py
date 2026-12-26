def get_batchnorm1d_summary(
    module,
    resolved_num_features=None,
):
    params = module.params

    num_features = params.get(
        "num_features",
        "auto",
    )

    if num_features == "auto":
        if resolved_num_features is None:
            features_text = "自动（待推断）"
        else:
            features_text = (
                f"{resolved_num_features}（自动）"
            )
    else:
        features_text = str(num_features)

    parts = [
        f"num_features：{features_text}",
        f"eps：{params.get('eps', 0.00001)}",
        f"momentum：{params.get('momentum', 0.1)}",
        f"affine：{params.get('affine', True)}",
        "track_running_stats："
        f"{params.get('track_running_stats', True)}",
        f"bias：{params.get('bias', True)}",
    ]

    return "；".join(parts)