def get_crossentropyloss_summary(module, **kwargs):
    num_classes = module.params.get(
        "num_classes",
        2,
    )
    reduction = module.params.get(
        "reduction",
        "mean",
    )
    label_smoothing = module.params.get(
        "label_smoothing",
        0.0,
    )
    ignore_index = module.params.get(
        "ignore_index",
        -100,
    )

    return (
        f"num_classes={num_classes}, "
        f"reduction={reduction}, "
        f"label_smoothing={label_smoothing}, "
        f"ignore_index={ignore_index}"
    )