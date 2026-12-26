import torch.nn as nn



def build_softmax(module, input_shape):
    raw = module.params.get("dim", 0)

    try:
        dim = int(raw)
    except (TypeError, ValueError):
        raise ValueError("dim must be an integer") from None

    # 画布的 dim 不含 batch 维：非负数整体后移一位，负数保持从末尾数
    torch_dim = dim + 1 if dim >= 0 else dim

    return nn.Softmax(dim=torch_dim)