"""Reattach only local file selections, retaining the training transform and split."""
from PySide6.QtWidgets import QFileDialog,QMessageBox


def choose_binding(w,kind):
    zh=w.studio.zh
    title='复评原始数据' if zh else 'Original evaluation data'
    try:
        from ui.build_sample_input_page import collect_data_source_params
        from ui.build_input_definition_page import collect_input_definition_params
        current=collect_data_source_params(w)
        current.update(collect_input_definition_params(w))
        if current['source']=='events':current['recipe']=w.studio.recipe
    except (ValueError,AttributeError):
        current={}
    available=current.get('source')==kind and any(current.get(k) for k in ('x_paths','file_paths','recipe'))
    if available:
        prompt=('使用样本输入页已选的文件和字段？将核对训练数据指纹。选择“否”可另选文件。' if zh else
                'Use the files and fields on Sample Input? Their fingerprint will be checked. Select No to browse.')
        answer=QMessageBox.question(w,title,prompt,QMessageBox.Yes|QMessageBox.No|QMessageBox.Cancel)
        if answer==QMessageBox.Yes:return current
        if answer!=QMessageBox.No:return None
    if kind=='numpy':
        files,_=QFileDialog.getOpenFileNames(w,'选择训练时的 NPZ 或 X 数组' if zh else 'Choose original NPZ or X arrays','', 'NumPy (*.npz *.npy)')
        if not files:return None
        ys=None
        if files[0].lower().endswith('.npy'):
            ys,_=QFileDialog.getOpenFileNames(w,'选择原始标签' if zh else 'Choose original label arrays','','NumPy (*.npy)')
            if not ys:return None
        return dict(source=kind,x_paths=files,y_paths=ys)
    if kind=='events':
        path,_=QFileDialog.getOpenFileName(w,title,'','JSON (*.json)')
        return dict(source=kind,recipe=path) if path else None
    if kind in ('csv','parquet'):
        paths,_=QFileDialog.getOpenFileNames(w,title,'','Tables (*.csv *.tsv)' if kind=='csv' else 'Parquet (*.parquet)')
        return dict(source=kind,file_paths=paths) if paths else None
    return None
