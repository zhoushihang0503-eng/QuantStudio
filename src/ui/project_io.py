"""项目文件的保存与载入：画布工作流 + 各页面控件取值 + 关联的最近一次运行。


文件格式：JSON，扩展名 .qsproj，默认目录为项目根目录下的 projects/。
保存与载入的内容都会写入日志面板。
"""
import importlib
import json
import re
from datetime import datetime
from pathlib import Path


from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QLineEdit,
    QMenu, QMessageBox, QSpinBox, QToolBar, QToolButton,
)


from core.training_plan import workflow_from_dict, workflow_to_dict
from i18n.translate import T
from ui.build_input_definition_page import collect_input_definition_params
from ui.build_sample_input_page import collect_data_source_params
from ui.build_training_params_page import collect_training_params


PROJECT_VERSION = 2
FILE_SUFFIX = ".qsproj"
SKIP_NAME_PARTS = ("language", "lang", "log")
LIST_ATTR_SUFFIXES = ("_files", "_paths")
RUN_FILES = ("plan.json", "workflow.json", "data_meta.json", "metrics.json",
             "model_best.pt", "model_last.pt")


REFRESH_CALLS = (
    ("ui.update_model_canvas", "update_model_canvas"),
    ("ui.update_workflow_summary", "update_workflow_summary"),
    ("ui.update_module_item_states", "update_module_item_states"),
)



# ---------- 日志与文本辅助 ----------
def _log(window, text):
    from core.privacy import sanitize
    text=sanitize(text)
    view = getattr(window, "log_view", None)
    if view is not None:
        view.appendPlainText(f"[{datetime.now().strftime('%H:%M:%S')}] {text}")



def _status(window, text):
    try:
        window.statusBar().showMessage(text)
    except Exception:
        pass



def _module_label(module):
    if isinstance(module, dict):
        for key in ("name", "display_name", "module_type", "type", "module"):
            value = module.get(key)
            if isinstance(value, str) and value:
                return value
        for value in module.values():
            if isinstance(value, str) and value:
                return value
    return "?"



def _workflow_text(module_dicts):
    labels = [_module_label(m) for m in module_dicts]
    return T("共 {} 个模块：{}", len(labels),
             " → ".join(labels) if labels else T("（空）"))



def _brief(params, limit=12):
    """把参数字典压缩成一行 key=value 文本；列表/字典只显示数量。"""
    if not isinstance(params, dict):
        return str(params)
    items = []
    for key, value in params.items():
        if value is None or value == "":
            continue
        if isinstance(value, (list, tuple, set)):
            items.append(f"{key}=[" + T("{}项", len(value)) + "]")
        elif isinstance(value, dict):
            items.append(f"{key}={{" + T("{}项", len(value)) + "}")
        else:
            items.append(f"{key}={value}")
    shown = items[:limit]
    if len(items) > limit:
        shown.append(T("…共 {} 项", len(items)))
    return ", ".join(shown) if shown else T("（无）")



def _log_params(window, title, func):
    try:
        _log(window, T("{}：{}", title, _brief(func(window))))
    except Exception as exc:
        _log(window, T("{}：读取失败（{}: {}）", title, type(exc).__name__, exc))



def _log_linked_run(window, run_dir):
    run_path = Path(run_dir)
    if not run_path.is_dir():
        _log(window, T("关联运行目录不存在：{}", run_dir))
        return
    present = [n for n in RUN_FILES if (run_path / n).is_file()]
    missing = [n for n in RUN_FILES if n not in present]
    _log(window, T("关联运行目录：{}", run_dir))
    if (run_path / "model_best.pt").is_file():
        size = (run_path / "model_best.pt").stat().st_size
        _log(window, T("权重文件 model_best.pt 可用（{} 字节），将在推理时载入模型", size))
    else:
        _log(window, T("该运行目录中没有 model_best.pt"))
    if missing:
        _log(window, T("运行目录缺少：{}", ", ".join(missing)))



# ---------- 路径与控件 ----------
def _project_root():
    from core.paths import _user_data_dir
    return _user_data_dir()



def _default_dir():
    d = _project_root() / "projects"
    d.mkdir(parents=True, exist_ok=True)
    return d



def _skip(name):
    low = name.lower()
    return any(p in low for p in SKIP_NAME_PARTS)



def _capture_widgets(window):
    combos, others, lists = {}, {}, {}
    for name, obj in list(vars(window).items()):
        if _skip(name):
            continue
        if isinstance(obj, QComboBox):
            combos[name] = {"text": obj.currentText(), "index": obj.currentIndex()}
        elif isinstance(obj, QCheckBox):
            others[name] = {"kind": "check", "value": bool(obj.isChecked())}
        elif isinstance(obj, (QSpinBox, QDoubleSpinBox)):
            others[name] = {"kind": "number", "value": obj.value()}
        elif isinstance(obj, QLineEdit):
            others[name] = {"kind": "text", "value": obj.text()}
        elif (
            isinstance(obj, list)
            and name.endswith(LIST_ATTR_SUFFIXES)
            and all(isinstance(x, str) for x in obj)
        ):
            lists[name] = list(obj)
    return combos, others, lists


_FILE_COUNT_ZH = re.compile(r"^已选 (\d+) 个文件$")
_FILE_COUNT_EN = re.compile(r"^(\d+) file\(s\) selected$")


def _localize_text(value):
    """还原输入框文字时，把保存时的"已选 N 个文件"按当前语言重新生成。"""
    if isinstance(value, str):
        match = _FILE_COUNT_ZH.match(value) or _FILE_COUNT_EN.match(value)
        if match:
            return T("已选 %d 个文件") % int(match.group(1))
    return value


def _restore_widgets(window, combos, others, lists):
    problems = []


    for name, info in combos.items():
        widget = getattr(window, name, None)
        if not isinstance(widget, QComboBox):
            problems.append(T("下拉框 {} 不存在", name))
            continue
        idx = widget.findText(info.get("text", ""))
        if idx < 0:
            idx = info.get("index", -1)
        if 0 <= idx < widget.count():
            widget.setCurrentIndex(idx)
        else:
            problems.append(T("下拉框 {} 的取值 {} 无法还原", name, repr(info.get('text'))))


    for name, items in lists.items():
        if name in ("numpy_x_files","numpy_y_files","data_files","parquet_files"):
            setattr(window, name, list(items))


    for name, info in others.items():
        widget = getattr(window, name, None)
        if widget is None:
            problems.append(T("控件 {} 不存在", name))
            continue
        try:
            kind = info["kind"]
            if kind == "check":
                widget.setChecked(bool(info["value"]))
            elif kind == "number":
                widget.setValue(info["value"])
            else:
                widget.setText(_localize_text(info["value"]))
        except Exception as exc:
            problems.append(T("控件 {} 还原失败: {}", name, exc))
    return problems



def _refresh_ui(window):
    problems = []
    for module_name, func_name in REFRESH_CALLS:
        try:
            func = getattr(importlib.import_module(module_name), func_name, None)
            if func is None:
                func = getattr(window, func_name, None)
            if func is None:
                problems.append(T("找不到刷新函数 {}.{}", module_name, func_name))
                continue
            func(window)
        except Exception as exc:
            problems.append(T("刷新 {} 失败: {}", func_name, exc))
    return problems



# ---------- 保存 / 载入 ----------
def _file_filter():
    return T("QuantStudio 项目 (*{})", FILE_SUFFIX) + ";;" + T("所有文件 (*)")



def save_project(window):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    start = str(_default_dir() / f"project_{stamp}{FILE_SUFFIX}")
    path, _ = QFileDialog.getSaveFileName(
        window, T("保存项目"), start, _file_filter()
    )
    if not path:
        return
    if not path.lower().endswith(FILE_SUFFIX):
        path += FILE_SUFFIX


    try:
        combos, others, lists = _capture_widgets(window)
        workflow_dict = workflow_to_dict(window.workflow)
        last_run = getattr(window, "last_run_dir", None)
        data = {
            "app": "QuantStudio",
            "project_version": PROJECT_VERSION,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "workflow": workflow_dict,
            "combos": combos,
            "widgets": others,
            "lists": lists,
            "last_run_dir": str(last_run) if last_run else None,
        }
        window.studio.pack(data)
        tmp = Path(path + ".tmp")
        tmp.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        tmp.replace(path)
        window.studio.dirty=False
        window.studio.name.setText(Path(path).stem)
    except Exception as exc:
        _log(window, T("项目保存失败：{}: {}", type(exc).__name__, exc))
        QMessageBox.critical(window, T("保存失败"), f"{type(exc).__name__}: {exc}")
        return


    _log(window, T("项目已保存：{}", path))
    _log(window, T("  画布工作流：{}", _workflow_text(workflow_dict.get('modules', []))))
    _log(window, T("  控件取值：{} 项，文件列表：{} 个",
                   len(combos) + len(others), len(lists)))
    if last_run:
        _log(window, T("  关联运行目录：{}", last_run))
    _status(window, T("项目已保存"))



def load_project(window):
    path, _ = QFileDialog.getOpenFileName(
        window, T("载入项目"), str(_default_dir()), _file_filter(),
    )
    if not path:
        return


    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("app") != "QuantStudio" or "workflow" not in data:
            raise ValueError(T("不是有效的 QuantStudio 项目文件"))
        if data.get("project_version", 0) > PROJECT_VERSION:
            raise ValueError(T("项目文件版本高于当前程序，无法载入"))
        new_workflow = workflow_from_dict(data["workflow"])
    except Exception as exc:
        _log(window, T("项目载入失败：{}: {}", type(exc).__name__, exc))
        QMessageBox.critical(window, T("载入失败"), f"{type(exc).__name__}: {exc}")
        return


    try:
        current = window.workflow
        if hasattr(current, "modules"):
            current.modules[:] = list(new_workflow.modules)
        else:
            window.workflow = new_workflow
    except Exception as exc:
        _log(window, T("项目载入失败：画布还原失败（{}）", exc))
        QMessageBox.critical(window, T("载入失败"), T("画布还原失败: {}", exc))
        return


    problems = _restore_widgets(
        window,
        data.get("combos", {}),
        data.get("widgets", {}),
        data.get("lists", {}),
    )
    window.studio.unpack(data)
    problems += _refresh_ui(window)


    window.studio.dirty=False
    window.studio.name.setText(Path(path).stem)
    saved_at = data.get("saved_at", T("未知时间"))
    _log(window, T("项目已载入：{}（保存于 {}）", path, saved_at))
    _log(window, T("画布工作流已载入：{}",
                   _workflow_text(data["workflow"].get("modules", []))))
    _log_params(window, T("样本输入参数已载入"), collect_data_source_params)
    _log_params(window, T("输入参数与标签已载入"), collect_input_definition_params)
    _log_params(window, T("训练参数已载入"), collect_training_params)


    last_run = data.get("last_run_dir")
    if last_run:
        window.last_run_dir = last_run
        _log_linked_run(window, last_run)
    else:
        _log(window, T("项目未关联训练运行，没有权重可用"))


    for problem in problems:
        _log(window, T("  未能完全还原：{}", problem))
    _status(window, T("项目已载入"))
    if problems:
        QMessageBox.warning(
            window, T("载入完成（有提示）"),
            T("已载入，但有以下项目未能完全还原：") + "\n\n" + "\n".join(problems[:15]),
        )