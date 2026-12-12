import json
from pathlib import Path

from PySide6.QtWidgets import (
    QAbstractButton, QComboBox, QDoubleSpinBox, QGroupBox, QLabel, QLineEdit,
    QPlainTextEdit, QSpinBox, QTabWidget, QTableWidget, QTextEdit, QToolButton,
    QWidget,
)

PROP = "_i18n_src"
MISSING = {}


def _has_cjk(text):
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _action_accessors(prefix, actions):
    for i, action in enumerate(actions):
        yield f"{prefix}{i}", action.text, action.setText


def _accessors(w):
    if isinstance(w, QLabel):
        yield "text", w.text, w.setText
    elif isinstance(w, QAbstractButton):
        yield "text", w.text, w.setText
    elif isinstance(w, QGroupBox):
        yield "title", w.title, w.setTitle
    if isinstance(w, (QLineEdit, QTextEdit, QPlainTextEdit)):
        yield "placeholder", w.placeholderText, w.setPlaceholderText
    if isinstance(w, (QSpinBox, QDoubleSpinBox)):
        yield "suffix", w.suffix, w.setSuffix
        yield "prefix", w.prefix, w.setPrefix
        yield "special", w.specialValueText, w.setSpecialValueText
    if isinstance(w, QComboBox):
        for i in range(w.count()):
            def _set(text, i=i):
                old = w.blockSignals(True)
                w.setItemText(i, text)
                w.blockSignals(old)
            yield f"item{i}", (lambda i=i: w.itemText(i)), _set
    if isinstance(w, QTabWidget):
        for i in range(w.count()):
            yield f"tab{i}", (lambda i=i: w.tabText(i)), (lambda t, i=i: w.setTabText(i, t))
    if isinstance(w, QTableWidget):
        for i in range(w.columnCount()):
            item = w.horizontalHeaderItem(i)
            if item is not None:
                yield f"header{i}", item.text, item.setText
    yield from _action_accessors("act", w.actions())
    if isinstance(w, QToolButton) and w.menu() is not None:
        yield from _action_accessors("menuact", w.menu().actions())
    yield "tooltip", w.toolTip, w.setToolTip


def _load(w):
    raw = w.property(PROP)
    return json.loads(raw) if raw else {}


def retranslate_all(window):
    """按原始中文文案重设所有静态控件文字；被程序改过的文字不接管。"""
    english = window.tr("语言：") != "语言："
    for w in [window, *window.findChildren(QWidget)]:
        state = _load(w)
        changed = False
        for key, get, set_ in _accessors(w):
            cur = get()
            entry = state.get(key)
            if entry is None:
                if not _has_cjk(cur):
                    continue
                entry = state[key] = {"src": cur, "applied": cur}
                changed = True
            if cur != entry["applied"]:
                continue
            new = window.tr(entry["src"])
            if english and new == entry["src"] and _has_cjk(new):
                MISSING.setdefault(new, f"{type(w).__name__}:{w.objectName() or key}")
            if new != cur:
                set_(new)
                entry["applied"] = new
                changed = True
        if changed:
            w.setProperty(PROP, json.dumps(state, ensure_ascii=False))
    if MISSING:
        Path("missing_widget_texts.txt").write_text(
            "\n".join(f"{k}\t{v}" for k, v in sorted(MISSING.items())),
            encoding="utf-8",
        )