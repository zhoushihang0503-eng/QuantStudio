"""Create local numeric NPZ archives without storing the original file path."""
from pathlib import Path
from PySide6.QtWidgets import (QDialog,QFormLayout,QFileDialog,QLabel,QLineEdit,
    QComboBox,QSpinBox,QDialogButtonBox,QMessageBox)
from training.data.series import windows


def launch(s):
    import pandas as pd
    import numpy as np
    from core.tasks import TASKS
    from ui.binding import probe
    w=s.w
    def tr(en,cn):return cn if s.zh else en
    title=tr('Time windows','时间窗口')
    source,_=QFileDialog.getOpenFileName(w,title,'','CSV (*.csv)')
    if not source:return
    try:
        table=pd.read_csv(source)
        numeric=list(table.select_dtypes(include='number').columns)
        if not numeric:raise ValueError()
    except Exception:
        QMessageBox.warning(w,title,tr('Choose a CSV with numeric columns.','请选择包含数值列的 CSV 文件。'))
        return
    dialog=QDialog(w)
    dialog.setWindowTitle(title)
    dialog.setMinimumWidth(700)
    form=QFormLayout(dialog)
    def combo(label,items):
        field=QComboBox()
        field.addItems(items)
        form.addRow(label,field)
        return field
    def number(label,value,low):
        field=QSpinBox()
        field.setRange(low,100000)
        field.setValue(value)
        form.addRow(label,field)
        return field
    mode=combo(tr('Targets','目标'),[tr('Future values','未来数值'),tr('Return and volatility (%)','收益率与波动率 (%)')])
    mode.setCurrentIndex(int(s.task=='multioutput_regression'))
    date=combo(tr('Date (ISO)','日期 (ISO)'),list(table.columns))
    target=combo(tr('Target / adjusted price','目标列 / 复权价'),numeric)
    fields=QLineEdit(numeric[0])
    form.addRow(tr('Input columns (comma-separated)','输入列（英文逗号分隔）'),fields)
    length=number(tr('Lookback (rows)','回看行数'),20,1)
    steps=QLineEdit('5,10' if mode.currentIndex() else '1')
    form.addRow(tr('Future offsets (rows)','未来步数（行）'),steps)
    mode.currentIndexChanged.connect(lambda i:steps.setText('5,10' if i else '1') if not steps.isModified() else None)
    split=QLineEdit('70,15,15')
    form.addRow(tr('Train, validation, test (%)','训练、验证、测试 (%)'),split)
    gap=number(tr('Extra gap (rows)','额外隔离行数'),0,0)
    note=QLabel(tr('Use rows sorted by date and only features known at the forecast origin. Cross-boundary targets are removed automatically. The loader fits scaling on training rows only. Use prepared numeric features, not future data.',
        '日期须递增。请仅输入预测当时已知的数值特征。自动剔除目标跨界的窗口，额外隔离行数可设为零。加载时只用训练集拟合标准化参数。'))
    note.setWordWrap(True)
    form.addRow(note)
    buttons=QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)
    while dialog.exec()==QDialog.Accepted:
        try:
            finance=bool(mode.currentIndex())
            inputs=[k.strip() for k in fields.text().split(',')]
            if len(set(inputs))!=len(inputs) or date.currentText() in inputs or date.currentText()==target.currentText():
                raise ValueError()
            dates=pd.to_datetime(table[date.currentText()].astype(str),format='%Y-%m-%d')
            horizons=[int(a) for a in steps.text().split(',')]
            parts=[int(a) for a in split.text().split(',')]
            arrays=windows(dates,table[inputs],table[target.currentText()],length.value(),
                           horizons,parts,finance,gap.value())
            width=int(np.prod(arrays['y_train'].shape[1:]))
            if width>s.size.maximum():raise ValueError()
        except (ValueError,TypeError,KeyError,OverflowError,MemoryError) as exc:
            QMessageBox.warning(w,title,tr('Check column names, dates, numeric values and split sizes. '+str(exc)[:120],
                '请检查列名、日期、数值和划分。各折须至少有两个有效窗口，价格须为正，划分合计为 100%。'))
            continue
        dest,_=QFileDialog.getSaveFileName(w,title,'windows.npz','NumPy (*.npz)')
        if not dest:return
        file=Path(dest)
        if file.suffix.lower()!='.npz':file=Path(dest+'.npz')
        try:
            with file.open('xb') as stream:np.savez_compressed(stream,**arrays)
        except OSError:
            QMessageBox.warning(w,title,tr('Choose a new writable file.','请使用可写目录中的新文件名。'))
            continue
        s.list.setCurrentRow(list(TASKS).index('multioutput_regression' if finance else 'forecasting'))
        s.size.setValue(width)
        s.preset.setCurrentText('LSTM')
        w.source_combo.setCurrentIndex(1)
        w.numpy_channel_check.setChecked(False)
        w.numpy_normalize_combo.setCurrentIndex(1)
        w.numpy_label_tf_combo.setCurrentIndex(0)
        w.maxsamples_spin.setValue(0)
        w.split_mode_combo.setCurrentIndex(1)
        s.gap.setValue(0)
        w.numpy_y_files.clear()
        w.numpy_y_input.clear()
        w.numpy_x_files[:]=[str(file)]
        w.numpy_x_input.setText(tr('1 file(s) selected','已选 1 个文件'))
        probe(s)
        return
