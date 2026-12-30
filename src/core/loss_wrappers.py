import torch
import torch.nn as nn


LOGITS = "logits"
PROBABILITIES = "probabilities"




class SoftmaxTracker(nn.Module):
    def __init__(self, softmax):
        super().__init__()
        self.softmax = softmax
 
    def forward(self,x):
        out=self.softmax(x)
        out._qs_input=x
        return out

    def release(self):
        pass


def class_logits(outputs, output_kind):
    """Resolve the scores from this forward pass, without caching a graph."""
    if output_kind == LOGITS:
        return outputs
    logits = getattr(outputs, "_qs_input", None)
    if output_kind != PROBABILITIES or logits is None:
        raise ValueError("Softmax output lost its matching input.")
    return logits


class AutoCrossEntropyLoss(nn.CrossEntropyLoss):
    def __init__(self, base, input_type=LOGITS, source=None):
        if not isinstance(base, nn.CrossEntropyLoss):
            raise TypeError("base 必须是 nn.CrossEntropyLoss")

        super().__init__(
            weight=base.weight,
            ignore_index=base.ignore_index,
            reduction=base.reduction,
            label_smoothing=base.label_smoothing,
        )

        if input_type not in (LOGITS, PROBABILITIES):
            raise ValueError(f"未知的输入类型：{input_type}")

        self.input_type = input_type


    def forward(self, outputs, target):
        return super().forward(class_logits(outputs, self.input_type), target)


def align_regression_target(loss_fn):
    """回归损失：标签是 (B,) 而输出是 (B,1) 时，自动把标签整形成输出的形状，避免广播。"""
    base = type(loss_fn)

    class _Aligned(base):
        def forward(self, input, target):
            if target.shape != input.shape and target.numel() == input.numel():
                target = target.reshape(input.shape)
            return super().forward(input, target)

    _Aligned.__name__ = base.__name__
    _Aligned.__qualname__ = base.__qualname__
    loss_fn.__class__ = _Aligned
    return loss_fn
