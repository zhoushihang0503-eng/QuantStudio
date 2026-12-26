def get_softmax_summary(
    module,
    resolved_channels=None,
):
    dim = module.params.get("dim", 0)
    return f"dim={dim}"