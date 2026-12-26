import torch


def make_optimizer(model, training, ext):
    name = training.get("optimizer", "adam")
    lr = float(training.get("learning_rate", 0.001))
    weight_decay = float(ext.get("weight_decay", 0.0))
    if name=="adamw":return torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=lr,
            momentum=float(ext.get("momentum", 0.0)),
            weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(
            model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"不支持的优化器：{name}")