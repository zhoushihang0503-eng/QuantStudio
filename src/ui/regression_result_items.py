"""回归任务的"训练结果"图：读取 regression.json，向 TrainingResults 注册结果图。


与分类对称：分类图读 confusion.json，回归图读 regression.json；
绘制都借用 TrainingResults 的 _new_plot / _matrix_plot / _add_item。
"""
import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt


from i18n.translate import T
from ui.build_training_charts import GOOD_COLOR, TRAIN_COLOR, VAL_COLOR


DIVERGING = "CET-D1"
POINT_BRUSH = (31, 119, 180, 90)



def _cmap(name, fallback="viridis"):
    try:
        return pg.colormap.get(name)
    except Exception:
        return pg.colormap.get(fallback)



def _ticks(labels, offset=0.5):
    return [[(i + offset, str(t)) for i, t in enumerate(labels)]]



def add_regression_items(widget, reg):
    y = np.asarray(reg.get("y_true") or [], dtype=float)
    p = np.asarray(reg.get("y_pred") or [], dtype=float)
    if y.size == 0 or y.size != p.size:
        return
    met = reg.get("metrics") or {}
    X = np.asarray(reg["X"], dtype=float) if reg.get("X") else None
    names = reg.get("feature_names") or []
    imp = reg.get("importance")
    acts = reg.get("activations") or []
    add = widget._add_item


    add(T("回归 · 预测值 vs 真实值"), lambda unit: _pred_true(widget, y, p, met))
    add(T("回归 · 残差图（误差 vs 预测值）"), lambda unit: _residual(widget, y, p))
    add(T("回归 · 误差分布直方图"), lambda unit: _error_hist(widget, y, p, met))
    if X is not None and imp:
        add(T("回归 · 置换特征重要性"), lambda unit: _importance(widget, names, imp))
    if X is not None:
        add(T("回归 · 特征相关性热力图（含目标）"),
            lambda unit: _correlation(widget, X, y, names))
    add(T("回归 · 按真实值分段的误差"), lambda unit: _error_by_bin(widget, y, p))
    add(T("回归 · 误差 vs 真实值（上=绝对，下=相对）"),
        lambda unit: _error_vs_true(widget, y, p))
    if X is not None and X.shape[1] >= 2:
        add(T("回归 · 误差散点图（两特征坐标，颜色=误差）"),
            lambda unit: _error_scatter(widget, X, y, p, names, imp, unit),
            units=[T("颜色=绝对误差"), T("颜色=相对误差（%）")])
    if acts:
        labels = [T("{}（{}，{} 个单元）", a["name"], a["type"], a["units"])
                  for a in acts]
        add(T("回归 · 激活层不激活比例（死神经元诊断）"),
            lambda unit: _activation(widget, acts, unit), units=labels)



def _rel_error(y, p):
    """相对误差(%)：|预测-真实| / max(|真实|, 下限)；下限=|真实|中位数的 5%。"""
    eps = max(0.05 * float(np.median(np.abs(y))), 1e-8)
    return np.abs(p - y) / np.maximum(np.abs(y), eps) * 100.0



def _pred_true(w, y, p, met):
    r2, mae = met.get("r2"), met.get("mae")
    head = "" if r2 is None else f"R²={r2:.3f}  MAE={mae:.3f}  "
    cap = y >= y.max() - 1e-9
    n_cap = int(cap.sum())
    mark = n_cap >= 5
    note = (T("；橙色=真实值取最大值 {} 的 {} 个样本（疑似被截断）",
              f"{y.max():g}", n_cap) if mark else "")
    plot = w._new_plot(
        T("测试集预测值 vs 真实值（{}显示 {} 个样本，虚线=完美预测{}）",
          head, len(y), note))
    keep = ~cap if mark else np.ones(len(y), dtype=bool)
    plot.addItem(pg.ScatterPlotItem(x=y[keep], y=p[keep], size=4, pen=None,
                                    brush=pg.mkBrush(*POINT_BRUSH)))
    if mark:
        plot.addItem(pg.ScatterPlotItem(x=y[cap], y=p[cap], size=4, pen=None,
                                        brush=pg.mkBrush(255, 127, 14, 110)))
    lo, hi = float(min(y.min(), p.min())), float(max(y.max(), p.max()))
    plot.addItem(pg.PlotDataItem([lo, hi], [lo, hi], pen=pg.mkPen(
        "r", width=1.5, style=Qt.PenStyle.DashLine)))
    plot.setXRange(lo, hi, padding=0.05)
    plot.setYRange(lo, hi, padding=0.05)
    plot.setLabel("bottom", T("真实值"))
    plot.setLabel("left", T("预测值"))



def _residual(w, y, p):
    res = p - y
    plot = w._new_plot(T("残差图（误差=预测−真实；红线=按预测值分段的平均误差，应贴近 0）"))
    plot.addItem(pg.ScatterPlotItem(x=p, y=res, size=4, pen=None,
                                    brush=pg.mkBrush(*POINT_BRUSH)))
    plot.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen(
        "k", width=1.2, style=Qt.PenStyle.DashLine)))
    order = np.argsort(p)
    chunks = [c for c in np.array_split(order, min(20, max(2, len(p) // 20))) if len(c)]
    xs = [float(p[c].mean()) for c in chunks]
    ys = [float(res[c].mean()) for c in chunks]
    plot.addItem(pg.PlotDataItem(xs, ys, pen=pg.mkPen("r", width=2),
                                 symbol="o", symbolSize=5, symbolBrush="r"))
    plot.setLabel("bottom", T("预测值"))
    plot.setLabel("left", T("误差（预测−真实）"))



def _error_hist(w, y, p, met):
    res = p - y
    counts, edges = np.histogram(res, bins=40)
    q90 = float(np.percentile(np.abs(res), 90))
    plot = w._new_plot(
        T("误差分布（均值 {}，标准差 {}，MAE {}，90% 样本 |误差|≤{}）",
          f"{res.mean():.3f}", f"{res.std():.3f}",
          f"{np.mean(np.abs(res)):.3f}", f"{q90:.3f}"))
    plot.addItem(pg.BarGraphItem(x0=edges[:-1], x1=edges[1:], height=counts,
                                 brush=TRAIN_COLOR))
    plot.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen(
        "k", width=1.2, style=Qt.PenStyle.DashLine)))
    plot.addItem(pg.InfiniteLine(pos=float(res.mean()), angle=90, pen=pg.mkPen(
        "r", width=1.5)))
    plot.setLabel("bottom", T("误差（预测−真实；红线=均值）"))
    plot.setLabel("left", T("样本数"))



def _importance(w, names, imp):
    drop = np.asarray(imp["r2_drop"], dtype=float)
    order = np.argsort(-drop)
    plot = w._new_plot(
        T("置换特征重要性（打乱该列后测试 R² 的下降量，越大越重要；基线 R²={}）",
          f"{imp['base_r2']:.3f}"))
    plot.addItem(pg.BarGraphItem(x0=0, y=np.arange(len(order)) + 0.5, height=0.7,
                                 width=drop[order], brush=TRAIN_COLOR))
    plot.getAxis("left").setTicks(_ticks([names[i] for i in order]))
    plot.invertY(True)
    plot.setYRange(0, len(order), padding=0.02)
    plot.setLabel("bottom", T("R² 下降量"))



def _correlation(w, X, y, names):
    Z = np.column_stack([X, y])
    corr = np.nan_to_num(np.corrcoef(Z, rowvar=False))
    labels = list(names) + [T("目标")]
    annotate = [[f"{v:.2f}" for v in row] for row in corr]
    w._matrix_plot(corr, (-1.0, 1.0), _cmap(DIVERGING),
                   T("特征相关性热力图（最后一行/列=目标；颜色关于 0 对称）"),
                   labels, annotate, T("相关系数"), "", "")



def _error_by_bin(w, y, p):
    edges = np.unique(np.quantile(y, np.linspace(0, 1, 11)))
    if len(edges) < 3:
        w._message(T("真实值取值太少，无法分段。"))
        return
    k = len(edges) - 1
    idx = np.clip(np.searchsorted(edges[1:-1], y, side="right"), 0, k - 1)
    mae = np.array([np.mean(np.abs(p[idx == b] - y[idx == b])) if np.any(idx == b)
                    else 0.0 for b in range(k)])
    cnt = np.array([int(np.sum(idx == b)) for b in range(k)])
    overall = float(np.mean(np.abs(p - y)))
    plot = w._new_plot(
        T("按真实值分段（等样本数）的 MAE，虚线=整体 MAE {}", f"{overall:.3f}"))
    plot.addItem(pg.BarGraphItem(x=np.arange(k) + 0.5, height=mae, width=0.7,
                                 brush=VAL_COLOR))
    plot.addItem(pg.InfiniteLine(pos=overall, angle=0, pen=pg.mkPen(
        GOOD_COLOR, width=1.5, style=Qt.PenStyle.DashLine)))
    for b in range(k):
        text = pg.TextItem(f"n={cnt[b]}", color="k", anchor=(0.5, 1.0))
        plot.addItem(text)
        text.setPos(b + 0.5, float(mae[b]))
    plot.getAxis("bottom").setTicks(
        _ticks([f"{edges[b]:.1f}~{edges[b + 1]:.1f}" for b in range(k)]))
    plot.setXRange(0, k, padding=0.02)
    plot.setLabel("bottom", T("真实值区间"))
    plot.setLabel("left", "MAE")



def _median_curve(x, v, bins=15):
    order = np.argsort(x)
    chunks = [c for c in np.array_split(order, min(bins, max(2, len(x) // 20))) if len(c)]
    return ([float(x[c].mean()) for c in chunks],
            [float(np.median(v[c])) for c in chunks])



def _error_vs_true(w, y, p):
    """上下两个子图共享横轴（真实值）：上=绝对误差，下=相对误差。"""
    abs_err = np.abs(p - y)
    rel_err = _rel_error(y, p)
    w._glw.clear()
    panels = []
    specs = (
        (T("绝对误差 vs 真实值（红线=分段中位数）"), abs_err, T("|误差|"),
         (31, 119, 180, 90)),
        (T("相对误差 vs 真实值（分母下限=|真实值|中位数的 5%）"), rel_err,
         T("相对误差 (%)"), (255, 127, 14, 90)),
    )
    for row, (title, values, label, color) in enumerate(specs):
        plot = w._glw.addPlot(row=row, col=0)
        for axis in ("left", "bottom"):
            plot.getAxis(axis).enableAutoSIPrefix(False)
        plot.setTitle(title)
        plot.addItem(pg.ScatterPlotItem(x=y, y=values, size=4, pen=None,
                                        brush=pg.mkBrush(*color)))
        xs, ys = _median_curve(y, values)
        plot.addItem(pg.PlotDataItem(xs, ys, pen=pg.mkPen("r", width=2),
                                     symbol="o", symbolSize=5, symbolBrush="r"))
        plot.setYRange(0, float(np.percentile(values, 99)) * 1.1, padding=0)
        plot.setLabel("left", label)
        if panels:
            plot.setXLink(panels[0])
        panels.append(plot)
    panels[-1].setLabel("bottom", T("真实值"))



def _pick_axes(names, imp, n_feat):
    low = [str(n).lower() for n in names]
    lon = next((i for i, n in enumerate(low) if "lon" in n), None)
    lat = next((i for i, n in enumerate(low) if "lat" in n), None)
    if lon is not None and lat is not None:
        return lon, lat, True
    if imp:
        top = np.argsort(-np.asarray(imp["r2_drop"], dtype=float))
        return int(top[0]), int(top[1]), False
    return 0, 1, False



def _error_scatter(w, X, y, p, names, imp, unit=-1):
    relative = unit == 1
    kind = T("相对误差(%)") if relative else T("绝对误差")
    xi, yi, geo = _pick_axes(names, imp, X.shape[1])
    err = _rel_error(y, p) if relative else np.abs(p - y)
    vmax = float(np.percentile(err, 95)) or 1.0
    order = np.argsort(err)
    colors = _cmap("inferno").map(np.clip(err[order] / vmax, 0, 1), mode="byte")
    brushes = [pg.mkBrush(int(c[0]), int(c[1]), int(c[2]), 200) for c in colors]
    plot = w._new_plot(
        T("误差散点图：横轴={}，纵轴={}；颜色={} 0~{}（深→浅，超过 95% 分位的按最浅色）",
          names[xi], names[yi], kind, f"{vmax:.2f}"))
    plot.addItem(pg.ScatterPlotItem(x=X[order, xi], y=X[order, yi], size=5,
                                    pen=None, brush=brushes))
    plot.setLabel("bottom", str(names[xi]))
    plot.setLabel("left", str(names[yi]))
    plot.setAspectLocked(geo)



def _activation(w, acts, unit):
    if unit < 0:
        n = len(acts)
        plot = w._new_plot(
            T("各激活层平均不激活比例（标注：死神经元数/总数；死=测试样本上始终不激活）"))
        plot.addItem(pg.BarGraphItem(x=np.arange(n) + 0.5,
                                     height=[a["mean"] * 100 for a in acts],
                                     width=0.6, brush=TRAIN_COLOR))
        for i, a in enumerate(acts):
            text = pg.TextItem(f"{a['dead']}/{a['units']}", color="k", anchor=(0.5, 1.0))
            plot.addItem(text)
            text.setPos(i + 0.5, a["mean"] * 100)
        plot.getAxis("bottom").setTicks(_ticks([a["name"] for a in acts]))
        plot.setXRange(0, n, padding=0.02)
        plot.setYRange(0, 110, padding=0)
        plot.setLabel("bottom", T("激活层"))
        plot.setLabel("left", T("不激活比例 (%)"))
        return
    a = acts[unit]
    vals = np.asarray(a["inactive"], dtype=float) * 100
    plot = w._new_plot(
        T("{}（{}）每个单元的不激活比例 · 平均 {}%，死神经元 {}/{}",
          a["name"], a["type"], f"{a['mean'] * 100:.1f}", a["dead"], a["units"]))
    plot.addItem(pg.BarGraphItem(x=np.arange(len(vals)) + 0.5, height=vals,
                                 width=0.8, brush=VAL_COLOR))
    plot.setXRange(0, len(vals), padding=0.02)
    plot.setYRange(0, 105, padding=0)
    plot.setLabel("bottom", T("单元编号"))
    plot.setLabel("left", T("不激活比例 (%)"))