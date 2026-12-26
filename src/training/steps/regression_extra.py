from training.evaluation import regression_metrics


def regression_extra(y_true, y_pred):
    if y_true is None or y_pred is None or y_true.size != y_pred.size:
        return {}
    return regression_metrics(y_true, y_pred)