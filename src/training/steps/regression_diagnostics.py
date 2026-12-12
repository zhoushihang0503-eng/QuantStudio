"""回归任务的测试集诊断数据（写入 run 目录的 regression.json），供"训练结果"页的回归图使用。

对应分类的 class_saliency.py：训练结束时算好数据，界面只读 json 作图，不需要模型。
任何一步出错都只丢掉那一部分数据，不影响训练结果。
"""
import numpy as np
import torch
import torch.nn as nn

MAX_SHOWN = 5000         # 写入 json 的测试样本数上限
MAX_PERM = 2000          # 置换重要性使用的样本数上限
PERM_REPEATS = 3         # 每个特征打乱次数
MAX_FEATURES = 64        # 超过则不做特征类的图
MAX_UNITS = 512          # 每个激活层最多记录的单元数
ACT_TYPES = (nn.ReLU, nn.ReLU6, nn.LeakyReLU, nn.ELU, nn.GELU, nn.SiLU)


def _lst(a, nd=5):
    return np.round(np.nan_to_num(np.asarray(a, dtype=np.float64)), nd).tolist()


def _metrics(y, p):
    err = p - y
    var = float(np.sum((y - y.mean()) ** 2))
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1.0 - np.sum(err ** 2) / var) if var > 0 else 0.0,
    }


def _predict(model, X, device, batch=4096):
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.as_tensor(X[i:i + batch], dtype=torch.float32, device=device)
            out.append(model(xb).detach().cpu().numpy().reshape(len(xb), -1))
    return np.concatenate(out, axis=0)


def _permutation_importance(model, device, X, y, rng):
    base_pred = _predict(model, X, device)
    if base_pred.shape[1] != 1:
        return None
    base = _metrics(y, base_pred[:, 0])
    r2_drop, mae_up = [], []
    for j in range(X.shape[1]):
        d_r2, d_mae = [], []
        for _ in range(PERM_REPEATS):
            Xp = X.copy()
            Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
            m = _metrics(y, _predict(model, Xp, device)[:, 0])
            d_r2.append(base["r2"] - m["r2"])
            d_mae.append(m["mae"] - base["mae"])
        r2_drop.append(float(np.mean(d_r2)))
        mae_up.append(float(np.mean(d_mae)))
    return {"base_r2": base["r2"], "base_mae": base["mae"],
            "r2_drop": _lst(r2_drop), "mae_increase": _lst(mae_up)}


def _activation_stats(model, device, X):
    """每个激活层（ReLU 等）每个单元在测试样本上"输入 <= 0（不激活）"的比例。"""
    acc = {}
    handles = []

    def make_hook(name):
        def hook(_module, inputs, _output):
            x = inputs[0].detach()
            if x.ndim < 2:
                return
            inactive = (x <= 0).float()
            dims = [d for d in range(inactive.ndim) if d != 1]
            total = inactive.sum(dim=dims).cpu().numpy().astype(np.float64)
            count = inactive.numel() // inactive.shape[1]
            if name in acc:
                acc[name][0] += total
                acc[name][1] += count
            else:
                acc[name] = [total, count]
        return hook

    kinds = {}
    for name, module in model.named_modules():
        if isinstance(module, ACT_TYPES):
            kinds[name] = type(module).__name__
            handles.append(module.register_forward_hook(make_hook(name)))
    if not handles:
        return []
    try:
        _predict(model, X, device)
    finally:
        for h in handles:
            h.remove()
    result = []
    for name, (total, count) in acc.items():
        frac = total / max(count, 1)
        result.append({
            "name": name or "(root)", "type": kinds.get(name, ""),
            "units": int(frac.size),
            "mean": float(frac.mean()),
            "dead": int(np.sum(frac >= 0.999)),
            "inactive": _lst(frac[:MAX_UNITS], 4),
        })
    return result


def regression_diagnostics(model, test_X, y_true, y_pred, feature_names=None, seed=0):
    try:
        y = np.asarray(y_true, dtype=np.float64).ravel()
        p = np.asarray(y_pred, dtype=np.float64).ravel()
        if y.size == 0 or y.size != p.size:
            return None
        rng = np.random.default_rng(seed)
        shown = np.sort(rng.choice(y.size, min(y.size, MAX_SHOWN), replace=False))
        data = {
            "task_type": "regression",
            "n_total": int(y.size), "n_shown": int(shown.size),
            "metrics": _metrics(y, p),
            "y_true": _lst(y[shown]), "y_pred": _lst(p[shown]),
        }
    except Exception:
        return None

    try:
        X = np.asarray(test_X, dtype=np.float32)
        if X.shape[0] != y.size:
            return data
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
    except Exception:
        return data

    try:
        if X.ndim == 2 and X.shape[1] <= MAX_FEATURES:
            n_feat = X.shape[1]
            names = list(feature_names) if feature_names else []
            if len(names) != n_feat:
                names = [f"特征{i}" for i in range(n_feat)]
            data["feature_names"] = [str(n) for n in names]
            data["X"] = _lst(X[shown], 4)
            try:
                sub = rng.choice(y.size, min(y.size, MAX_PERM), replace=False)
                imp = _permutation_importance(model, device, X[sub], y[sub], rng)
                if imp is not None:
                    data["importance"] = imp
            except Exception:
                pass
        try:
            sub = rng.choice(y.size, min(y.size, MAX_PERM), replace=False)
            acts = _activation_stats(model, device, X[sub])
            if acts:
                data["activations"] = acts
        except Exception:
            pass
    finally:
        model.train(was_training)
    return data
