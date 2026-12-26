"""训练计划：把各页面的声明合成一份可序列化、可校验的 dict。不依赖 Qt。"""
import json
import os
from datetime import datetime

SCHEMA_VERSION = 2

SOURCES = ("csv", "numpy", "builtin", "parquet", "demo","events")
SPLIT_MODES = ("random", "temporal")
OPTIMIZERS = ("adam", "sgd", "rmsprop","adamw")


# ---------- 扩展参数解析 ----------
def _to_bool(text):
    value = str(text).strip().lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise ValueError("应为 True 或 False")


def _to_class_weight(text):
    """格式 '0:1,1:1.5' -> {0: 1.0, 1: 1.5}"""
    result = {}
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        key, sep, value = part.partition(":")
        if not sep:
            raise ValueError("格式应为 类别:权重，逗号分隔")
        weight = float(value)
        if weight <= 0:
            raise ValueError("权重必须大于 0")
        result[int(key)] = weight
    if not result:
        raise ValueError("不能为空")
    return result


def _int_min(minimum):
    def parse(text):
        value = int(str(text).strip())
        if value < minimum:
            raise ValueError(f"应不小于 {minimum}")
        return value
    return parse


def _float_range(low, high, low_open=False, high_open=False):
    def parse(text):
        value = float(str(text).strip())
        if (value <= low if low_open else value < low) or (
            value >= high if high_open else value > high
        ):
            raise ValueError(f"应在 {low} 到 {high} 之间")
        return value
    return parse


EXTENDED_PARSERS = {
    "lr_decay_steps": _int_min(1),
    "lr_decay_rate": _float_range(0.0, 1.0, low_open=True),
    "early_stopping_patience": _int_min(1),
    "early_stopping_restore_best": _to_bool,
    "class_weight": _to_class_weight,
    "weight_decay": _float_range(0.0, 1e9),
    "momentum": _float_range(0.0, 1.0, high_open=True),
}


def parse_extended_params(extended):
    """返回 (typed_dict, errors)。未知参数名视为错误。"""
    typed, errors = {}, []
    for name, text in (extended or {}).items():
        parser = EXTENDED_PARSERS.get(name)
        if parser is None:
            errors.append(f"训练参数：未知扩展参数 {name}")
            continue
        try:
            typed[name] = parser(text)
        except (ValueError, TypeError) as exc:
            errors.append(f"训练参数：{name} = {text!r} 无效（{exc}）")
    return typed, errors


# ---------- 计划组装 ----------
def default_resume():
    """续训接口（第一版仅预留，不启用）。"""
    return {
        "enabled": False,
        "run_dir": None,
        "checkpoint": "model_last.pt",
        "extra_epochs": None,
    }


def assemble_plan(data_source, input_definition, training, workflow, name=None, resume=None):
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "name": name or "",
        "data_source": data_source,
        "input_definition": input_definition,
        "training": training,
        "workflow": workflow,
        "resume": resume or default_resume(),
    }


# ---------- 校验 ----------
def validate_plan(plan):
    """返回错误消息列表；为空表示通过。只检查声明本身，不读文件。"""
    errors = []

    ds = plan.get("data_source") or {}
    source = ds.get("source")
    if source not in SOURCES:
        errors.append("数据源：未选择有效的数据源")
    elif source in ("csv", "parquet"):
        if not ds.get("file_paths"):
            errors.append("数据源：未选择数据文件")
    elif source == "numpy":
        if not ds.get("x_paths"):
            errors.append("数据源：未选择 NumPy 数据文件")
        elif len(ds["x_paths"]) > 1 and any(
            str(p).lower().endswith(".npz") for p in ds["x_paths"]
        ):
            errors.append("数据源：多选拼接暂只支持 .npy，不支持多个 .npz")
    elif source == "builtin":
        if not ds.get("dataset"):
            errors.append("数据源：未选择内置数据集")

    if ds.get("split_mode") not in SPLIT_MODES:
        errors.append("数据划分：划分方式无效")
    ratios = [ds.get("split_train", 0), ds.get("split_val", 0), ds.get("split_test", 0)]
    if abs(sum(ratios) - 1.0) > 1e-6:
        errors.append(f"数据划分：三个比例之和应为 100%（当前 {round(sum(ratios) * 100, 2)}%）")
    if ds.get("split_train", 0) <= 0:
        errors.append("数据划分：训练比例必须大于 0")
    if ds.get("max_samples", 0) < 0:
        errors.append("数据划分：最大样本数不能为负")

    idef = plan.get("input_definition") or {}
    if source in ("csv", "parquet") and not idef.get("auto_complete", True):
        if not idef.get("label_column"):
            errors.append("输入与标签：手动模式下必须指定标签列")

    tr = plan.get("training") or {}
    if tr.get("optimizer") not in OPTIMIZERS:
        errors.append("训练参数：优化器无效")
    if not tr.get("learning_rate", 0) > 0:
        errors.append("训练参数：学习率必须大于 0")
    if tr.get("batch_size", 0) < 1:
        errors.append("训练参数：批大小必须不小于 1")
    if tr.get("epochs", 0) < 1:
        errors.append("训练参数：训练轮数必须不小于 1")
    _typed, ext_errors = parse_extended_params(tr.get("extended_params"))
    errors.extend(ext_errors)

    """
    out = str(tr.get("output_dir") or "").strip()
    if out:
        from pathlib import Path
        from core.paths import is_writable_dir
        target = os.path.expanduser(out)
        if os.path.exists(target) and not os.path.isdir(target):
            errors.append("训练参数：保存目录不是文件夹")
        elif not is_writable_dir(Path(target)):
            errors.append(f"训练参数：保存目录无法写入：{out}")
    """

    wf = plan.get("workflow")
    if not wf or not wf.get("modules"):
        errors.append("模型结构：画布工作流为空")

    resume = plan.get("resume") or {}
    if resume.get("enabled") and not resume.get("run_dir"):
        errors.append("续训：已启用但未指定运行目录")

    return errors


def get_typed_training(plan):
    """返回训练参数 dict，其中 extended_params 已转换为正确类型。"""
    training = dict(plan["training"])
    typed, errors = parse_extended_params(training.get("extended_params"))
    if errors:
        raise ValueError("; ".join(errors))
    training["extended_params"] = typed
    return training


# ---------- 工作流序列化 ----------
def workflow_to_dict(workflow):
    """把 core.workflow.Workflow 转成可 JSON 序列化的 dict。

    模块顺序即链顺序；params 原样保留（对话框保存的均为
    int/float/str/bool/list，可序列化；意外类型降级为字符串）。
    """
    modules = []
    for module in workflow.modules:
        modules.append({"name": module.name, "params": dict(module.params)})
    return {"modules": modules}


def workflow_from_dict(data):
    """从 dict 重建 Workflow；用于推理时重建模型结构。"""
    from core.workflow import Workflow, WorkflowModule

    workflow = Workflow()
    for item in (data or {}).get("modules", []):
        module = WorkflowModule(name=item["name"], params=dict(item.get("params", {})))
        workflow.modules.append(module)
    return workflow


# ---------- JSON 读写 ----------
def save_plan(plan, path):
    """原子写入：先写临时文件再替换，避免中途中断留下半份文件。"""
    path = os.fspath(path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def load_plan(path):
    with open(os.fspath(path), "r", encoding="utf-8") as f:
        plan = json.load(f)
    version = plan.get("schema_version")
    if version not in (1,SCHEMA_VERSION):
        raise ValueError(f"不支持的计划版本：{version}（当前为 {SCHEMA_VERSION}）")
    return plan