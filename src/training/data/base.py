"""数据载入统一契约：DataBundle / DatasetMeta / load_bundle 入口。

所有适配器只依赖 numpy；torch 的引入留给训练器。
load_bundle(params) 是 compile 生成代码与训练器唯一的取数入口。
"""
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from training.data.numpy_adapter import load_numpy
from training.data.builtin_adapter import load_builtin


@dataclass
class DatasetMeta:
    """一次载入的元信息，训练后原样写入 data_meta.json。"""
    source: str = ""
    x_shape: list = field(default_factory=list)      # 单样本形状，如 [28,28] 或 [784]
    dtype: str = ""
    num_classes: int = 0
    class_names: list = field(default_factory=list)
    class_counts: dict = field(default_factory=dict)  # 仅训练集
    split: dict = field(default_factory=dict)         # 模式/比例/各折样本数
    seed: int = None
    normalization: dict = field(default_factory=dict) # 训练时的预处理，推理需复现
    notes: list = field(default_factory=list)         # 自动处理记录（展平、标签转换等）


@dataclass
class DataBundle:
    train_X: np.ndarray = None
    train_y: np.ndarray = None
    val_X: np.ndarray = None      # 允许为 None（训练比例 100%）
    val_y: np.ndarray = None
    test_X: np.ndarray = None
    test_y: np.ndarray = None
    meta: DatasetMeta = field(default_factory=DatasetMeta)


from training.data.tables import table_data, demo
ADAPTERS = {
    "csv":table_data,"parquet":table_data,"demo":demo,
    "numpy": load_numpy,
    "builtin": load_builtin,
}


def load_bundle(data_source_params):
    """按声明载入并划分数据。只做声明过的处理，不做任何额外变换。"""
    source = data_source_params.get("source")
    p=data_source_params
    if (source=="builtin" and (p.get("preserve",True) or p.get("dataset")!="MNIST")) or (source=="numpy" and not p.get("y_paths") and len(p.get("x_paths",[]))==1 and str(p["x_paths"][0]).lower().endswith(".npz")):
        from training.data.archive import preserved
        result=preserved(p)
        if result is not None:return result
    if source=="events":
        from training.data.events import load
        return load(data_source_params)
    adapter = ADAPTERS.get(source)
    if adapter is None:
        raise ValueError(f"不支持的数据源：{source}")
    X, y, meta = adapter(data_source_params)

    max_samples = int(data_source_params.get("max_samples") or 0)
    if 0 < max_samples < len(X):
        X, y = X[:max_samples], y[:max_samples]
        meta.notes.append(f"已限制样本数为 {max_samples}")

    import hashlib
    task=data_source_params.get("task")
    if task in ("reconstruction","anomaly_detection"): y=X
    if not np.isfinite(X).all() or not np.isfinite(y).all():raise ValueError("Non-finite samples")
    if task and task!="multiclass":
        meta.class_names=[]
        meta.num_classes=0
    digest=hashlib.sha256()
    for a in (X,y):
        digest.update(str((a.shape,a.dtype)).encode())
        digest.update(np.ascontiguousarray(a).data)
    digest.update(str((getattr(meta,"feature_names",[]),meta.class_names)).encode())
    meta.fingerprint=digest.hexdigest()
    return _split_bundle(X, y, meta, data_source_params)


# ---------- 划分 ----------
def _split_bundle(X, y, meta, params):
    mode = params.get("split_mode", "random")
    ratios = (float(params.get("split_train", 0.7)),
              float(params.get("split_val", 0.15)),
              float(params.get("split_test", 0.15)))
    seed = params.get("seed")
    stratify = bool(params.get("stratify", False)) and mode == "random"

    if min(ratios)<0 or abs(sum(ratios)-1)>1e-6 or ratios[0]<=0:raise ValueError("Invalid split ratios")
    n = len(X)
    counts = _apply_ratios(n, ratios)
    meta.split = {"mode": mode, "ratios": ratios, "counts": counts}
    meta.seed = seed

    if mode == "temporal":
        gap=int(params.get('temporal_gap',0))
        if gap<0 or (gap and ((sum(counts[1:]) and counts[0]<=gap) or (counts[1] and counts[2] and counts[1]<=gap))):
            raise ValueError('Temporal gap leaves an empty fold.')
        idx_train = range(0, counts[0] - (gap if sum(counts[1:]) else 0))
        idx_val = range(counts[0], counts[0] + counts[1] - (gap if counts[2] else 0))
        meta.split['gap']=gap
        idx_test = range(counts[0] + counts[1], n)
        train_X, train_y = X[idx_train], y[idx_train]
        val_X = X[idx_val] if counts[1] else None
        val_y = y[idx_val] if counts[1] else None
        test_X = X[idx_test] if counts[2] else None
        test_y = y[idx_test] if counts[2] else None
    else:
        rng = random.Random(seed)
        indices = list(range(n))
        if stratify:
            by_class = {}
            for i, label in enumerate(_scalar_labels(y)):
                by_class.setdefault(label, []).append(i)
            for group in by_class.values():
                rng.shuffle(group)
            buckets = {0: [], 1: [], 2: []}
            for label, group in sorted(by_class.items()):
                c = _apply_ratios(len(group), ratios)
                pos = 0
                for k in range(3):
                    buckets[k].extend(group[pos:pos + c[k]])
                    pos += c[k]
            take = list(buckets.values())
        else:
            rng.shuffle(indices)
            take = [indices[:counts[0]],
                    indices[counts[0]:counts[0] + counts[1]],
                    indices[counts[0] + counts[1]:]]
        train_X, train_y = X[take[0]], y[take[0]]
        val_X = X[take[1]] if counts[1] else None
        val_y = y[take[1]] if counts[1] else None
        test_X = X[take[2]] if counts[2] else None
        test_y = y[take[2]] if counts[2] else None

    if mode=="temporal":take=[idx_train,idx_val,idx_test]
    meta.split["counts"]=[len(a) for a in take]
    meta.split["indices"]=[list(a) for a in take]
    if not len(train_y):raise ValueError("Empty training fold")
    if meta.num_classes and train_y is not None:
        meta.class_counts = {
            str(k): int(v) for k, v in
            zip(*np.unique(_scalar_labels(train_y), return_counts=True))
        }
    return DataBundle(train_X, train_y, val_X, val_y, test_X, test_y, meta)


def _apply_ratios(n, ratios):
    """按比例切分，余数从前往后补给（保证训练折不小于声明比例）。"""
    cuts = [int(n * r) for r in ratios]
    leftover = n - sum(cuts)
    for i in range(leftover):
        cuts[i % 3] += 1
    return cuts


def _scalar_labels(y):
    """把 (N,) 或 (N,k) 的标签统一成可分层的 (N,) 类别编号。"""
    y = np.asarray(y)
    if y.ndim == 1:
        return y
    return np.argmax(y, axis=-1)
