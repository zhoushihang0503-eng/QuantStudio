"""Softmax 记录层与可自动识别输入类型的交叉熵。

- SoftmaxTracker：包住 nn.Softmax，前向时记下自己的输入（logits）和输出（概率）。
  不含参数，因此不会改变 state_dict 的键。
- AutoCrossEntropyLoss：nn.CrossEntropyLoss 的子类。
    input_type == "logits"        -> 与 nn.CrossEntropyLoss 完全一致（内部 log_softmax）。
    input_type == "probabilities" -> 输入已是 softmax 之后的概率，不再做 softmax；
        优先用 SoftmaxTracker 记下的 logits 走稳定的 log_softmax 路径，数值等价于对概率取 -log(p)，
        并保留 weight / ignore_index / label_smoothing / reduction 的全部语义；
        取不到记录时退回 -log(clamp(p, 1e-7))（此时不支持 label_smoothing）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

LOGITS = "logits"
PROBABILITIES = "probabilities"

_EPS = 1e-7


class SoftmaxTracker(nn.Module):
    def __init__(self, softmax):
        super().__init__()
        self.softmax = softmax
        self.last_logits = None
        self.last_output = None

    def forward(self, x):
        output = self.softmax(x)
        self.last_logits = x
        self.last_output = output
        return output

    def release(self):
        self.last_logits = None
        self.last_output = None


def _same_tensor(a, b):
    if a is b:
        return True
    return (
        a is not None
        and b is not None
        and a.shape == b.shape
        and a.data_ptr() == b.data_ptr()
    )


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
        self._source = [source]

    def forward(self, outputs, target):
        if self.input_type == LOGITS:
            return super().forward(outputs, target)

        source = self._source[0]

        if (
            source is not None
            and source.last_logits is not None
            and _same_tensor(source.last_output, outputs)
        ):
            return super().forward(source.last_logits, target)

        if self.label_smoothing:
            raise ValueError(
                "输入为概率且无法取得对应的 logits 时，"
                "不支持 label_smoothing"
            )

        log_probs = torch.log(outputs.clamp_min(_EPS))

        return F.nll_loss(
            log_probs,
            target,
            weight=self.weight,
            ignore_index=self.ignore_index,
            reduction=self.reduction,
        )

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