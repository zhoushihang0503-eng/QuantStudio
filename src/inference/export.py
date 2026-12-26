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
    out = Path(predictor.run_dir) / paths.REPORTS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _name(predictor, index):
    names = predictor.class_names
    index = int(index)
    return names[index] if names and 0 <= index < len(names) else str(index)


def _class_columns(predictor, n, *, zh=True):
    if not zh:
        return [f"Probability_{_name(predictor, i)}" for i in range(n)]
    return [f"概率_{_name(predictor, i)}" for i in range(n)]


def _write(path, header, rows):
    with open(path, "w", newline="", encoding=ENCODING) as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _confusion_rows(predictor, matrix, *, zh=True):
    m = np.asarray(matrix, dtype=float)
    n = len(m)
    diag = np.diag(m)
    row, col = m.sum(axis=1), m.sum(axis=0)
    recall = np.divide(diag, row, out=np.zeros(n), where=row > 0)
    precision = np.divide(diag, col, out=np.zeros(n), where=col > 0)
    total = m.sum()
    corner, recall_label, precision_label = (
        ("真实\\预测", "召回率", "精确率") if zh else ("Actual\\Predicted", "Recall", "Precision")
    )
    header = [corner] + [_name(predictor, j) for j in range(n)] + [recall_label]
    rows = [[_name(predictor, i)] + [int(v) for v in m[i]] + [f"{recall[i]:.4f}"]
            for i in range(n)]
    rows.append([precision_label] + [f"{p:.4f}" for p in precision]
                + [f"{(diag.sum() / total) if total else 0:.4f}"])
    return header, rows


def export_evaluation(predictor, report, *, zh=True):
    """导出复现评估结果，返回生成的文件列表。"""
    out = _reports_dir(predictor)
    split = report["split"]
    tag = (f"推理_评估_{SPLIT_NAMES.get(split, split)}_{predictor.weights}" if zh
           else f"evaluation_{split}_{predictor.weights}")
    samples_file = out / (f"{tag}_逐样本.csv" if zh else f"{tag}_samples.csv")
    matrix_file = out / (f"{tag}_混淆矩阵.csv" if zh else f"{tag}_confusion_matrix.csv")
    files = []
    if report["task"] in ("forecasting","multioutput_regression"):
        from training.data.series import columns,restore,errors
        spec=report.get("series")
        y,p=[restore(report[k],spec) for k in ("y_true","y_pred")]
        names=columns(y.shape[1:],spec)
        dates=report.get("origins",[])
        labels=["预测起点" if zh else "Origin"] if len(dates) else ["Index"]
        for name in names:
            labels.extend([name+s for s in ((" 实际"," 预测") if zh else (" actual"," prediction"))])
        rows=([dates[i] if len(dates) else i]+np.stack([a,b],-1).ravel().tolist() for i,(a,b) in enumerate(zip(y,p)))
        scores=errors(y,p)
        return [_write(samples_file,labels,rows),_write(out/(tag+"_metrics.csv"),
            ["输出" if zh else "Output","MAE","RMSE","R2"],
            [[k,v["mae"],v["rmse"],v["r2"]] for k,v in zip(names,scores)])]
    if "scores" in report:
        import json
        rows=([i,json.dumps(np.asarray(t).tolist()),json.dumps(np.asarray(p).tolist())] for i,(t,p) in enumerate(zip(report["y_true"],report["y_pred"])))
        return [_write(out/"predictions.csv",["index","target","prediction"],rows)]
    if report["task"] == "cls":
        y_true, y_pred, probs = report["y_true"], report["y_pred"], report["probs"]
        header = (["序号", "真实", "预测", "是否正确", "置信度"] if zh else
                  ["Index", "Actual", "Predicted", "Correct", "Confidence"])
        header += _class_columns(predictor, probs.shape[1], zh=zh)
        rows = [[i, _name(predictor, y_true[i]), _name(predictor, y_pred[i]),
                 int(y_true[i] == y_pred[i]), f"{probs[i, y_pred[i]]:.6f}"]
                + [f"{v:.6f}" for v in probs[i]] for i in range(len(y_true))]
        files.append(_write(samples_file, header, rows))
        header, rows = _confusion_rows(predictor, report["confusion"], zh=zh)
        files.append(_write(matrix_file, header, rows))
    else:
        y_true, y_pred = report["y_true"], report["y_pred"]
        rows = [[i, f"{t:.6f}", f"{p:.6f}", f"{p - t:.6f}"]
                for i, (t, p) in enumerate(zip(y_true, y_pred))]
        files.append(_write(samples_file,
                            ["序号", "真实值", "预测值", "误差"] if zh else
                            ["Index", "Actual", "Predicted", "Error"], rows))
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
        if getattr(predictor,"task",None) in ("forecasting","multioutput_regression"):
            from training.data.series import columns
            header=["Source"]+columns(output["pred"].shape[1:],predictor.data_meta.get("series"))
        rows = [[names[i]] + [f"{v:.6f}" for v in values[i]] for i in range(len(names))]
    return [_write(path, header, rows)]