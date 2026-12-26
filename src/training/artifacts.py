"""训练产物层：一次运行一个目录，保存/读取计划、元信息、指标与权重。

目录结构（文件名常量来自 core.paths）：
    runs/<run_id>/
        plan.json / workflow.json / data_meta.json / metrics.json
        model_best.pt / model_last.pt / log.txt

权重文件用 torch 保存；本模块其余部分不依赖 torch，
便于在没有训练环境的机器上只做元信息查看。
"""
import json
import os
from copy import deepcopy
from pathlib import Path

from core import paths
from core.training_plan import load_plan, save_plan


# ---------- 创建与列举 ----------
def create_run(name=None, runs_root=None):
    """新建运行目录并返回 Path；runs_root 为用户指定的保存根目录（None=默认位置）。"""
    if runs_root:
        runs_root = Path(runs_root).expanduser()
    run_dir = paths.create_run_dir(name, runs_root)
    if runs_root:
        paths.register_runs_root(runs_root)
    return run_dir


def list_runs():
    """返回含 plan.json 的运行目录列表（最新在前）。"""
    return paths.list_run_dirs()


# ---------- 计划与元信息 ----------
def save_run_plan(run_dir, plan):
    """保存 plan.json 与 workflow.json（同一份结构的两种视图）。"""
    run_dir = Path(run_dir)
    from core.privacy import snapshot
    import hashlib
    stored=snapshot(plan)
    from core.privacy import session_bind
    session_bind(stored['data_source'].get('binding_id'),plan['data_source'])
    stored["schema_version"]=2
    recipe=dict(recipe_version=1,source=stored.pop("data_source"))
    stored.pop("input_definition",None)
    task=dict(id=stored.pop("task",None),loss=stored.pop("loss",None),version=1)
    for name,obj in (("task",task),("data_recipe",recipe)):
        file=name+".json"
        _save_json(run_dir,file,obj)
        stored[name]={"path":file,"sha256":hashlib.sha256((run_dir/file).read_bytes()).hexdigest()}
    save_plan(stored,run_dir/paths.PLAN_FILE)
    workflow = plan.get("workflow") or {}
    tmp = run_dir / (paths.WORKFLOW_FILE + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(workflow, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, run_dir / paths.WORKFLOW_FILE)


def load_run_plan(run_dir):
    from core.privacy import resolve
    import hashlib
    plan=load_plan(Path(run_dir)/paths.PLAN_FILE)
    if plan.get("schema_version")==2:
        for name in ("task","data_recipe"):
            ref=plan.pop(name)
            path=Path(run_dir)/(name+".json")
            raw=path.read_bytes()
            if path.is_symlink() or ref["path"]!=path.name or hashlib.sha256(raw).hexdigest()!=ref["sha256"]:
                raise ValueError("Invalid run metadata: "+name)
            obj=json.loads(raw)
            if name=="task":
                if obj["id"]:plan.update(task=obj["id"],loss=obj["loss"])
            else:plan["data_source"]=obj["source"]
    plan=resolve(plan)
    plan["data_source"].setdefault("preserve",False)
    return plan


def save_data_meta(run_dir, meta):
    """meta：x_shape、dtype、num_classes、class_names、class_counts、
    split、seed、normalization（均值/方差等）、notes。"""
    _save_json(run_dir, paths.DATA_META_FILE, meta)


def load_data_meta(run_dir):
    return _load_json(run_dir, paths.DATA_META_FILE)


def save_metrics(run_dir, metrics):
    """整体覆写 metrics.json：{"epochs": [...], "final": {...}}。"""
    _save_json(run_dir, paths.METRICS_FILE, metrics)


def load_metrics(run_dir):
    return _load_json(run_dir, paths.METRICS_FILE)


def append_log(run_dir, text):
    with open(Path(run_dir) / paths.LOG_FILE, "a", encoding="utf-8") as f:
        from core.privacy import sanitize
        f.write(sanitize(text).rstrip("\n") + "\n")


def _save_json(run_dir, filename, data):
    run_dir = Path(run_dir)
    tmp = run_dir / (filename + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, run_dir / filename)


def _load_json(run_dir, filename):
    path = Path(run_dir) / filename
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------- 权重（torch）----------
def save_best_weights(run_dir, model):
    """只保存推理所需的 state_dict。

    必须 deepcopy：直接引用 model.state_dict() 会被后续训练继续改写。
    """
    import torch

    state = deepcopy(model.state_dict())
    tmp = Path(run_dir) / (paths.BEST_WEIGHTS_FILE + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, Path(run_dir) / paths.BEST_WEIGHTS_FILE)


def save_last_checkpoint(run_dir, model, optimizer, epoch, extra=None):
    """续训用完整检查点：模型权重 + 优化器状态 + 轮次。"""
    import torch

    payload = {
        "model_state_dict": deepcopy(model.state_dict()),
        "optimizer_state_dict": deepcopy(optimizer.state_dict()),
        "epoch": epoch,
    }
    if extra:
        payload.update(extra)
    tmp = Path(run_dir) / (paths.LAST_CHECKPOINT_FILE + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, Path(run_dir) / paths.LAST_CHECKPOINT_FILE)


def load_best_weights(run_dir, model):
    """把最佳权重载入已构建好的模型，返回 model。

    weights_only=True 只反序列化张量与基本类型；
    map_location="cpu" 先落 CPU，避免 GPU 内存峰值。
    """
    import torch

    path = Path(run_dir) / paths.BEST_WEIGHTS_FILE
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model


def load_last_checkpoint(run_dir):
    """返回完整检查点 dict（model_state_dict / optimizer_state_dict / epoch）。"""
    import torch

    path = Path(run_dir) / paths.LAST_CHECKPOINT_FILE
    return torch.load(path, map_location="cpu", weights_only=True)


# ---------- 推理侧：剥离损失模块 ----------
def workflow_for_inference(workflow_dict, loss_names=("Output",)):
    """返回去掉链尾损失模块后的结构 dict，供推理重建模型。

    画布链尾的 Output 占位与 *Loss 模块只服务于训练
    （build_model 返回的 loss_fn）；推理时不需要。
    判定规则：从链尾向前，模块名以 "Loss" 结尾或属于 loss_names 的
    连续段被剥离；其余模块原样保留。
    """
    modules = list((workflow_dict or {}).get("modules", []))

    def is_loss(name):
        return name in loss_names or name.endswith("Loss")

    cut = 0
    for module in reversed(modules):
        if is_loss(module.get("name", "")):
            cut += 1
        else:
            break
    kept = modules[: len(modules) - cut] if cut else modules
    return {"modules": kept}
