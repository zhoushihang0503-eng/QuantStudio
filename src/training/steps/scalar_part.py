_NON_SCALAR_KEYS = ("confusion", "class_names", "mean_prob", "saliency", "saliency_counts", "regression_data")


def scalar_part(result):
    return {k: v for k, v in result.items() if k not in _NON_SCALAR_KEYS}