"""RGB previews and saliency views. Overlay images are never saved with a run."""
import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImage, QIcon, QPixmap
from PySide6.QtWidgets import QFileDialog, QMessageBox
from i18n.translate import T


def preview(studio, bundle):
    x, y = bundle.train_X[:24], bundle.train_y[:24]
    names = bundle.meta.class_names or []
    rows = []
    for a, label in zip(x, y):
        idx = int(label)
        name = names[idx] if 0 <= idx < len(names) else str(idx)
        rows.append(['', str(idx), name, '  '.join(f'{v:.3g}' for v in a.flat[:6])])
    studio.table(rows, ['RGB' if x.shape[1] == 3 else 'Gray', 'ID',
                        '类别' if studio.zh else 'Class', 'X'])
    table = studio.preview
    table.setIconSize(QSize(72, 72))
    table.setColumnWidth(0, 94)
    table.setColumnWidth(1, 52)
    table.setColumnWidth(2, max(110, table.columnWidth(2)))
    for i, a in enumerate(x):
        pixels = a.transpose(1, 2, 0)
        if pixels.shape[2] == 1:
            pixels = np.repeat(pixels, 3, axis=2)
        if bundle.meta.normalization.get('divide_by_255') or (a.min() >= 0 and a.max() <= 1):
            pixels = pixels * 255
        data = np.ascontiguousarray(np.clip(np.rint(pixels), 0, 255), dtype=np.uint8)
        h, w, _ = data.shape
        image = QImage(data.data, w, h, 3*w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(image).scaled(72, 72, Qt.KeepAspectRatio)
        table.item(i, 0).setIcon(QIcon(pix))
        table.setRowHeight(i, 80)


def attach_rgb(widget, sal, labels):
    def draw(unit):
        from ui.build_training_results import MAX_TILES, _colormap, WEIGHT_COLORMAP
        idx = widget.rgb_mode.currentIndex()
        values = sal.mean(axis=1) if idx == 0 else sal[:, idx-1]
        title = T('类别显著图（logit 对输入的平均梯度）') + '  ·  ' + widget.rgb_mode.currentText()
        if unit < 0:
            limit = min(len(values), MAX_TILES)
            if limit < len(values):
                title += T('（仅显示前 {} 个）', limit)
            widget._show_tiles(values[:limit], labels[:limit], title,
                               5 if limit == 10 else int(np.ceil(np.sqrt(limit))),
                               mag_name='g', bar_label=T('梯度'))
            return
        a = values[unit]
        bound = float(np.abs(a).max()) or 1.0
        widget._matrix_plot(a, (-bound, bound), _colormap(WEIGHT_COLORMAP),
                            f'{title} · {labels[unit]}', None, None, T('梯度'),
                            '', '', hide_axes=True)
    widget._add_item(T('类别显著图（logit 对输入的平均梯度）'), draw, units=labels)
    widget._items[-1]['rgb'] = sal


def overlay(widget):
    from PIL import Image
    import pyqtgraph as pg
    idx = widget._combo.currentIndex()
    unit = widget._unit_combo.currentIndex() - 1
    if idx < 0 or unit < 0:
        return
    item = widget._items[idx]
    sal = item['rgb'][unit]
    h, w = sal.shape[-2:]
    path, _ = QFileDialog.getOpenFileName(widget, widget.overlay_button.text(), '',
                                         'Images (*.png *.jpg *.jpeg *.bmp)')
    if not path:
        return
    try:
        with Image.open(path) as im:
            rgb = np.asarray(im.convert('RGB').resize((w,h), Image.BILINEAR))
    except (OSError, ValueError, Image.DecompressionBombError):
        QMessageBox.warning(widget,'QuantStudio',T('无法读取图片'))
        return
    channel = widget.rgb_mode.currentIndex()
    a = sal.mean(axis=0) if channel == 0 else sal[channel-1]
    strength = np.abs(a) / (np.abs(a).max() or 1.0)
    color = np.where((a > 0)[:,:,None], [255,32,32], [24,92,255])
    alpha = .85 * strength[:,:,None]
    blended = np.uint8(rgb * (1-alpha) + color * alpha)
    widget._glw.clear()
    for col, (title, pixels) in enumerate([(T('原图'), rgb),
            (T('类别平均梯度叠加')+' · '+item['units'][unit]+' · '+widget.rgb_mode.currentText(), blended)]):
        plot = widget._glw.addPlot(row=0, col=col, title=title)
        plot.addItem(pg.ImageItem(pixels, axisOrder='row-major', levels=(0,255)))
        plot.invertY(True)
        plot.setAspectLocked(True)
        plot.hideAxis('left')
        plot.hideAxis('bottom')
