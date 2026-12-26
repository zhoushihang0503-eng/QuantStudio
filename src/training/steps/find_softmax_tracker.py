from core.loss_wrappers import PROBABILITIES, SoftmaxTracker


def find_softmax_tracker(model):
    """模型输出为概率时，返回末端的 SoftmaxTracker；否则返回 None。"""
    if getattr(model, "output_kind", None) != PROBABILITIES:
        return None
    for layer in reversed(list(model.children())):
        if isinstance(layer, SoftmaxTracker):
            return layer
    return None