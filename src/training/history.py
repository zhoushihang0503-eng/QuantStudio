"""读取某次运行的逐轮训练记录（metrics.json 优先，缺失时从 log.txt 恢复）。

不依赖 Qt / torch；供 trainer（续训时把历史带进新的 metrics.json）和
训练过程图的回放（show_run）共用。
"""
import ast
import json
import re
from pathlib import Path

_LOG_PATTERN = re.compile(r"epoch (\d+): (\{.*\})")


def _read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _records_from_log(path):
    """metrics.json 缺失（如训练中途崩溃）时，从 log.txt 的 "epoch N: {...}" 行恢复。"""
    records = {}
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    for line in text.splitlines():
        match = _LOG_PATTERN.search(line)
        if not match:
            continue
        try:
            record = ast.literal_eval(match.group(2))
        except Exception:
            continue
        if isinstance(record, dict):
            record.setdefault("epoch", int(match.group(1)))
            records[int(match.group(1))] = record
    return [records[k] for k in sorted(records)]


def load_run_history(run_dir, max_epoch=None):
    """返回 {epochs, confusion, class_names, best_epoch, test, source}。

    epochs：逐轮记录列表（续训得到的运行已包含此前的全部历史）；
    confusion：[{epoch, matrix}]（每轮验证混淆矩阵，仅分类且类别数不多时有）；
    max_epoch：只保留不超过该轮次的记录（从最佳权重续训时用）。
    """
    run_dir = Path(run_dir)
    metrics = _read_json(run_dir / "metrics.json") or {}
    records = list(metrics.get("epochs") or [])
    source = "metrics.json" if records else None
    if not records:
        records = _records_from_log(run_dir / "log.txt")
        source = "log.txt" if records else None
    conf = _read_json(run_dir / "confusion.json") or {}
    confusion = list(conf.get("val_per_epoch") or [])
    if max_epoch is not None:
        records = [r for r in records if r.get("epoch", 0) <= max_epoch]
        confusion = [c for c in confusion if c.get("epoch", 0) <= max_epoch]
    return {"epochs": records, "confusion": confusion,
            "class_names": conf.get("class_names"),
            "best_epoch": metrics.get("best_epoch"),
            "test": metrics.get("test"), "source": source}