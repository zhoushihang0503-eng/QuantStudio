"""推理结果导出（不依赖 Qt）：把评估/预测结果写成 CSV，保存到 <run_dir>/reports/。

文件名带权重标记（best / last），编码 utf-8-sig（Excel 直接打开中文不乱码）。
"""
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from core import paths

try:
    from i18n.translate import T
except Exception:
    def T(text, *args):
        return text.format(*args) if args else text

ENCODING = "utf-8-sig"
SPLIT_NAMES = {"train": "训练集", "val": "验证集", "test": "测试集"}


def _reports_dir(predictor):
    out = Path(predictor.run_dir) / paths.REPORTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    return out


def _name(predictor, index):
    names = predictor.class_names
    index = int(index)
    return names[index] if names and 0 <= index < len(names) else str(index)


def _class_columns(predictor, n):
    return [f"概率_{_name(predictor, i)}" for i in range(n)]


def _write(path, header, rows):
    with open(path, "w", newline="", encoding=ENCODING) as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _confusion_rows(predictor, matrix):
    m = np.asarray(matrix, dtype=float)
    n = len(m)
    diag = np.diag(m)
    row, col = m.sum(axis=1), m.sum(axis=0)
    recall = np.divide(diag, row, out=np.zeros(n), where=row > 0)
    precision = np.divide(diag, col, out=np.zeros(n), where=col > 0)
    total = m.sum()
    header = ["真实\\预测"] + [_name(predictor, j) for j in range(n)] + ["召回率"]
    rows = [[_name(predictor, i)] + [int(v) for v in m[i]] + [f"{recall[i]:.4f}"]
            for i in range(n)]
    rows.append(["精确率"] + [f"{p:.4f}" for p in precision]
                + [f"{(diag.sum() / total) if total else 0:.4f}"])
    return header, rows


def export_evaluation(predictor, report):
    """导出复现评估结果，返回生成的文件列表。"""
    out = _reports_dir(predictor)
    split = report["split"]
    tag = f"推理_评估_{SPLIT_NAMES.get(split, split)}_{predictor.weights}"
    files = []
    if report["task"] == "cls":
        y_true, y_pred, probs = report["y_true"], report["y_pred"], report["probs"]
        header = (["序号", "真实", "预测", "是否正确", "置信度"]
                  + _class_columns(predictor, probs.shape[1]))
        rows = [[i, _name(predictor, y_true[i]), _name(predictor, y_pred[i]),
                 int(y_true[i] == y_pred[i]), f"{probs[i, y_pred[i]]:.6f}"]
                + [f"{v:.6f}" for v in probs[i]] for i in range(len(y_true))]
        files.append(_write(out / f"{tag}_逐样本.csv", header, rows))
        header, rows = _confusion_rows(predictor, report["confusion"])
        files.append(_write(out / f"{tag}_混淆矩阵.csv", header, rows))
    else:
        y_true, y_pred = report["y_true"], report["y_pred"]
        rows = [[i, f"{t:.6f}", f"{p:.6f}", f"{p - t:.6f}"]
                for i, (t, p) in enumerate(zip(y_true, y_pred))]
        files.append(_write(out / f"{tag}_逐样本.csv",
                            ["序号", "真实值", "预测值", "误差"], rows))
    return files


def export_predictions(predictor, inputs, output):
    """导出外部文件预测结果，返回生成的文件列表。"""
    out = _reports_dir(predictor)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out / f"推理_预测_{predictor.weights}_{stamp}.csv"
    names, labels = inputs["names"], inputs["labels"]
    if predictor.is_cls:
        probs, pred = output["probs"], output["pred"]
        header = ["来源", "预测", "置信度"]
        if labels is not None:
            header += ["真实", "是否正确"]
        header += _class_columns(predictor, probs.shape[1])
        rows = []
        for i, source in enumerate(names):
            row = [source, _name(predictor, pred[i]), f"{probs[i, pred[i]]:.6f}"]
            if labels is not None:
                row += [_name(predictor, labels[i]), int(int(labels[i]) == int(pred[i]))]
            rows.append(row + [f"{v:.6f}" for v in probs[i]])
    else:
        values = np.asarray(output["pred"]).reshape(len(names), -1)
        header = ["来源"] + [f"预测值_{j}" for j in range(values.shape[1])]
        rows = [[names[i]] + [f"{v:.6f}" for v in values[i]] for i in range(len(names))]
    return [_write(path, header, rows)]