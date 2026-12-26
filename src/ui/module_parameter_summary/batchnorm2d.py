def get_batchnorm2d_summary(module, resolved_channels=None):
    params = module.params
    num_features = params.get("num_features", "auto")
    if str(num_features).strip().lower() in {
        "", "auto", "auto-infer", "automatic"
    }:
        if resolved_channels is None:
            features_text = "Auto (unknown)"
        else:
            features_text = f"{resolved_channels} (auto)"
    else:
        features_text = str(num_features)
    return (
        f"num_features={features_text}, "
        f"eps={params.get('eps', 1e-5)}, "
        f"momentum={params.get('momentum', 0.1)}, "
        f"affine={params.get('affine', True)}, "
        f"track_running_stats={params.get('track_running_stats', True)}"
    )