import json
import os
from pathlib import Path


def update_metrics_json(run_dir, epoch_records, summary_extra=None):
    """每轮增量重写 metrics.json（原子写）；强关/掉电后已完成的轮次不丢。"""
    payload = {"epochs": epoch_records}
    if summary_extra:
        payload.update(summary_extra)
    path = Path(run_dir) / "metrics.json"
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)