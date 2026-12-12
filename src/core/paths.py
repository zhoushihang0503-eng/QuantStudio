"""运行目录与路径解析。不依赖 Qt，可在 GUI 与 exe 打包环境下使用。"""
import os
import re
import sys
import json
from datetime import datetime
from pathlib import Path

RUNS_DIR_ENV = "QUANTSTUDIO_RUNS_DIR"
REPORTS_DIR = "reports"
# 一次运行目录内的标准文件名（训练、推理、续训共用）
PLAN_FILE = "plan.json"
WORKFLOW_FILE = "workflow.json"
DATA_META_FILE = "data_meta.json"
METRICS_FILE = "metrics.json"
BEST_WEIGHTS_FILE = "model_best.pt"
LAST_CHECKPOINT_FILE = "model_last.pt"
LOG_FILE = "log.txt"
ROOTS_FILE = "runs_roots.json"

def _is_frozen():
    return bool(getattr(sys, "frozen", False))


def _app_base_dir():
    """源码运行：项目根目录（src 的上一级）；PyInstaller 打包：exe 所在目录。"""
    if _is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def _user_data_dir():
    """exe 所在目录不可写（如 Program Files）时的回退位置。"""
    if sys.platform.startswith("win"):
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "QuantStudio"


def _is_writable_dir(path):
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False
is_writable_dir = _is_writable_dir

def get_runs_root():
    """运行目录根。优先级：环境变量 > 应用目录/runs > 用户数据目录/runs。"""
    override = os.environ.get(RUNS_DIR_ENV)
    if override:
        root = Path(override).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root

    candidate = _app_base_dir() / "runs"
    if _is_writable_dir(candidate):
        return candidate

    fallback = _user_data_dir() / "runs"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def get_dataset_cache_root():
    """内置数据集（MNIST 等）的缓存目录。优先应用目录，不可写则回退用户数据目录。"""
    candidate = _app_base_dir() / "data_cache"
    if _is_writable_dir(candidate):
        return candidate
    fallback = _user_data_dir() / "data_cache"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def _safe_name(name):
    name = re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+", "_", (name or "").strip())
    return name.strip("_")[:40]


def create_run_dir(name=None, runs_root=None):
    """创建 runs/<时间戳>_<名称>/ 并返回路径；同名冲突时追加序号。"""
    root = Path(runs_root) if runs_root else get_runs_root()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe = _safe_name(name)
    base = f"{stamp}_{safe}" if safe else stamp

    run_dir = root / base
    index = 1
    while run_dir.exists():
        index += 1
        run_dir = root / f"{base}_{index}"
    run_dir.mkdir(parents=True)
    return run_dir

def _roots_file():
    return _user_data_dir() / ROOTS_FILE


def get_known_roots():
    """用户曾经指定过的运行保存根目录（最近使用在前，仅返回仍存在的）。"""
    try:
        data = json.loads(_roots_file().read_text(encoding="utf-8"))
        roots = [Path(p) for p in data if isinstance(p, str)]
    except (OSError, ValueError):
        return []
    return [r for r in roots if r.is_dir()]


def register_runs_root(path):
    """记住用户指定的保存根目录；失败不影响训练。"""
    root = str(Path(path).expanduser().resolve())
    known = [str(r.resolve()) for r in get_known_roots()]
    if root in known:
        known.remove(root)
    known.insert(0, root)
    try:
        target = _roots_file()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(known[:20], ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, target)
    except OSError:
        pass


def list_run_dirs(runs_root=None):
    """列出含 plan.json 的运行目录，按名称倒序（最新在前）。
    不指定 runs_root 时，合并默认目录与所有记过的自定义目录。"""
    if runs_root:
        roots = [Path(runs_root)]
    else:
        roots = [get_runs_root()] + get_known_roots()
    seen, runs = set(), []
    for root in roots:
        key = str(root.resolve())
        if key in seen or not root.exists():
            continue
        seen.add(key)
        runs += [p for p in root.iterdir()
                 if p.is_dir() and (p / "plan.json").exists()]
    return sorted(runs, key=lambda p: p.name, reverse=True)



