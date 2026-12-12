from collections import OrderedDict



import torch
import torch.nn as nn



from core.loss_wrappers import (
    AutoCrossEntropyLoss,
    LOGITS,
    PROBABILITIES,
    SoftmaxTracker,
    align_regression_target,
)
from core.module_registry import (
    get_module_capability,
    get_module_definition,
    is_torch_module,
)
from core.shape_inference.propagation import (
    propagate_workflow,
)


class _MaxPool2dWithIndices(nn.Module):
    def __init__(self, pool):
        super().__init__()
        self.pool = pool
        self.last_indices = None


    def forward(self, x):
        output, indices = self.pool(x)
        self.last_indices = indices
        return output


def _sample_input(input_shape, batch_size=2):
    if (
        input_shape.height is not None
        and input_shape.width is not None
    ):
        dims = (
            input_shape.channels,
            input_shape.height,
            input_shape.width,
        )
    elif input_shape.length is not None:
        dims = (input_shape.channels, input_shape.length)
    else:
        dims = (input_shape.channels,)


    return torch.zeros(batch_size, *dims)


def _expected_numel(shape):
    if shape is None or shape.channels is None:
        return None


    total = shape.channels


    for value in (shape.length, shape.height, shape.width):
        if value is not None:
            total *= value


    return total


def _wrap_cross_entropy(loss_fn, tail_softmax, sample, label):
    """交叉熵自动识别前一层输出的类型。

    前一层（跳过 Output）是 Softmax -> 输入为概率，交叉熵内部不再做 softmax；
    否则 -> 输入为 logits，交叉熵内部做 softmax（与 nn.CrossEntropyLoss 一致）。
    """
    if not isinstance(loss_fn, nn.CrossEntropyLoss):
        return loss_fn


    if tail_softmax is None:
        return AutoCrossEntropyLoss(loss_fn, LOGITS)


    softmax_dim = tail_softmax.softmax.dim
    class_dims = {1, 1 - sample.dim()}


    if softmax_dim not in class_dims:
        shown = softmax_dim - 1 if softmax_dim >= 0 else softmax_dim

        raise ValueError(
            f"{label}：交叉熵前的 Softmax 必须沿类别维计算"
            "（类别维是样本的第一个轴，dim 应为 0；"
            f"输出为二维时 -1 亦可），当前 dim={shown}"
        )


    return AutoCrossEntropyLoss(
        loss_fn,
        PROBABILITIES,
        tail_softmax,
    )


def build_model(workflow):
    modules = workflow.modules


    if not modules:
        raise ValueError("工作流为空，无法构建模型")


    infos = propagate_workflow(workflow)


    first_definition = get_module_definition(
        infos[0].module_type
    )


    if first_definition["category"] != "input":
        raise ValueError("工作流必须以输入层开始")


    sample = _sample_input(infos[0].output_shape)
    native_layout = False
    layers = OrderedDict()
    loss_fn = None
    tail_softmax = None


    for index, (module, info) in enumerate(
        zip(modules, infos)
    ):
        definition = get_module_definition(
            info.module_type
        )


        if definition["category"] == "loss":
            if index != len(modules) - 1:
                raise ValueError(
                    f"损失函数（{module.name}）"
                    "必须位于工作流末尾"
                )


            label = (
                f"第 {index + 1} 个模块"
                f"（{module.name}）"
            )


            try:
                builder = get_module_capability(
                    info.module_type,
                    "torch_builder",
                )
            except (
                ImportError,
                AttributeError,
                ValueError,
            ):
                raise ValueError(
                    f"{label}：尚未接入 PyTorch 构建"
                ) from None


            try:
                loss_fn = builder(module)
            except (
                ValueError,
                TypeError,
            ) as error:
                raise ValueError(
                    f"{label}：{error}"
                ) from error


            loss_fn = _wrap_cross_entropy(
                loss_fn,
                tail_softmax,
                sample,
                label,
            )


            continue


        if not is_torch_module(info.module_type):
            continue


        label = f"第 {index + 1} 个模块（{module.name}）"


        try:
            builder = get_module_capability(
                info.module_type,
                "torch_builder",
            )
        except (ImportError, AttributeError, ValueError):
            raise ValueError(
                f"{label}：尚未接入 PyTorch 构建"
            ) from None


        try:
            layer = builder(module, info.input_shape)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{label}：{error}") from error


        if (
            isinstance(layer, nn.MaxPool2d)
            and layer.return_indices
        ):
            layer = _MaxPool2dWithIndices(layer)


        if isinstance(layer, nn.Softmax):
            layer = SoftmaxTracker(layer)


        layer.eval()


        layer_input = sample


        if isinstance(
            layer,
            (nn.LSTM, nn.MultiheadAttention),
        ) and not native_layout:
            layer_input = sample.permute(2, 0, 1)


        try:
            with torch.no_grad():
                if isinstance(layer, nn.MultiheadAttention):
                    result = layer(
                        layer_input,
                        layer_input,
                        layer_input,
                    )
                else:
                    result = layer(layer_input)
        except (RuntimeError, IndexError) as error:
            raise ValueError(
                f"{label}：实际张量形状与模型不匹配（{error}）"
            ) from error


        if isinstance(result, tuple):
            if len(result) == 0 or not isinstance(
                result[0],
                torch.Tensor,
            ):
                raise ValueError(
                    f"{label}：返回了不支持的输出类型"
                )


            result = result[0]


        if not isinstance(result, torch.Tensor):
            raise ValueError(
                f"{label}：返回了不支持的输出类型"
            )


        sample = result
        native_layout = isinstance(
            layer,
            (nn.LSTM, nn.MultiheadAttention),
        )


        if isinstance(layer, SoftmaxTracker):
            tail_softmax = layer
        elif definition["category"] != "output":
            tail_softmax = None


        if sample.dim() == 2:
            expected = _expected_numel(info.output_shape)
            actual = sample[0].numel()


            if expected is not None and expected != actual:
                raise ValueError(
                    f"{label}：实际输出形状 "
                    f"{tuple(sample.shape[1:])} "
                    "与推导形状不一致"
                )


        layers[f"{index + 1:02d}_{info.module_type}"] = layer


    if not layers:
        raise ValueError("工作流中没有可构建的模块")


    for layer in layers.values():
        if isinstance(layer, SoftmaxTracker):
            layer.release()


    model = nn.Sequential(layers)
    model.output_kind = (
        PROBABILITIES if tail_softmax is not None else LOGITS
    )
    model.train()

    if isinstance(loss_fn, (nn.MSELoss, nn.L1Loss)):
        loss_fn = align_regression_target(loss_fn)
        
    return model, loss_fn
