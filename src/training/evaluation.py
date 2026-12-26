"""评估工具：任务类型判定、混淆矩阵、回归指标及日志文本格式化（不依赖 Qt / torch）。"""
import numpy as np
import unicodedata

try:
    from i18n.translate import T
except Exception:
    def T(text, *args):
        return text.format(*args) if args else text
    
CLASSIFICATION_LOSSES = ("crossentropy", "nll", "bce")


def task_type_from_loss(loss_name):
    """由损失模块名判定任务类型：classification / regression。"""
    name = (loss_name or "").lower()
    if any(key in name for key in CLASSIFICATION_LOSSES):
        return "classification"
    return "regression"


def confusion_matrix(y_true, y_pred, num_classes):
    """返回 num_classes x num_classes 整数矩阵，行=真实类别，列=预测类别。"""
    y_true = np.asarray(y_true, dtype=np.int64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.int64).ravel()
    valid = (
        (y_true >= 0) & (y_true < num_classes)
        & (y_pred >= 0) & (y_pred < num_classes)
    )
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true[valid], y_pred[valid]), 1)
    return cm


def accuracy_from_confusion(cm):
    cm = np.asarray(cm)
    total = cm.sum()
    return float(np.trace(cm) / total) if total else 0.0


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    err = y_pred - y_true
    mse = float(np.mean(err ** 2)) if err.size else 0.0
    mae = float(np.mean(np.abs(err))) if err.size else 0.0
    var = float(np.sum((y_true - y_true.mean()) ** 2)) if err.size else 0.0
    r2 = float(1.0 - np.sum(err ** 2) / var) if var > 0 else 0.0
    return {"mse": mse, "mae": mae, "r2": r2}


CJK_COLS = 1.67   # 日志面板字体中一个中文字符约占的"西文字符宽度"，按截图实测标定


def _cols(text):
    return sum(CJK_COLS if unicodedata.east_asian_width(ch) in ("W", "F") else 1
               for ch in text)


def _ljust_cols(text, cols):
    return text + " " * max(1, round(cols - _cols(text)))


def _rjust_cols(text, cols):
    return " " * max(1, round(cols - _cols(text))) + text


def format_confusion_matrix(matrix, class_names=None, *, zh=False):
    """把混淆矩阵格式化成对齐的文本表，含每类召回率、精确率和总体准确率。

    matrix: n×n 的整数列表（行=真实类别，列=预测类别）。
    中文标签按 CJK_COLS 折算显示宽度来补空格，使各行数字列对齐。
    """
    n = len(matrix)
    names = [str(x) for x in class_names] if class_names else [str(i) for i in range(n)]
    corner, recall_label, precision_label = (
        ("真\\预", "召回", "精确率") if zh else ("Actual\\Predicted", "Recall", "Precision")
    )
    width = max(7, round(_cols(recall_label)) + 1,
                max((round(_cols(x)) for x in names), default=0) + 3,
                max((len(str(v)) for row in matrix for v in row), default=0) + 1)
    label_cols = max(width + 1, round(_cols(corner)) + 1, round(_cols(precision_label)) + 1)

    row_totals = [sum(row) for row in matrix]
    col_totals = [sum(matrix[i][j] for i in range(n)) for j in range(n)]
    total = sum(row_totals)
    correct = sum(matrix[i][i] for i in range(n))
    overall_acc = correct / total if total else 0.0

    def _fmt(value):
        return f"{value:.2f}" if isinstance(value, float) else str(value)

    lines = [_ljust_cols(corner, label_cols)
             + "".join(_rjust_cols(x, width) for x in names)
             + _rjust_cols(recall_label, width)]
    for i, row in enumerate(matrix):
        recall = row[i] / row_totals[i] if row_totals[i] else 0.0
        cells = "".join(str(v).rjust(width) for v in row)
        lines.append(_ljust_cols(names[i], label_cols) + cells
                     + _fmt(recall).rjust(width))

    precisions = [matrix[j][j] / col_totals[j] if col_totals[j] else 0.0
                  for j in range(n)]
    lines.append(_ljust_cols(precision_label, label_cols)
                 + "".join(_fmt(p).rjust(width) for p in precisions)
                 + _fmt(overall_acc).rjust(width))
    return "\n".join(lines)