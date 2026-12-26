def get_mseloss_summary(module, **kwargs):
    reduction = module.params.get(
        "reduction",
        "mean",
    )

    return f"reduction={reduction}"