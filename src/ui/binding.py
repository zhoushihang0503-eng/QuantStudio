from pathlib import Path
from PySide6.QtCore import QObject,Signal,QThread,Slot,Qt
from PySide6.QtWidgets import QSpinBox,QLabel,QCompleter
from training.data.archive import inspect_npz,resolve_pairs
from core.privacy import sanitize


class Job(QThread):
    returned=Signal(object,object)
    def __init__(self,parent,work):
        super().__init__(parent)
        self.work=work
    def run(self):
        try:
            result=self.work()
        except Exception as exc:
            self.returned.emit(None,sanitize(exc))
        else:self.returned.emit(result,None)


class Queue(QObject):
    def __init__(self,w):
        super().__init__(w)
        self.jobs={}
        self.w=w
    def launch(self,tag,work,done):
        job=Job(self,work)
        self.jobs[tag]=job
        job.done=done
        job.tag=tag
        job.returned.connect(self.finish,Qt.QueuedConnection)
        job.finished.connect(job.deleteLater)
        job.start()
    @Slot(object,object)
    def finish(self,value,error):
        job=self.sender()
        if job and self.jobs.get(job.tag) is job:
            self.jobs.pop(job.tag)
            if not getattr(self.w,'closing',False):job.done(value,error)


def install(s):
    w=s.w
    s.jobs=Queue(w)
    s.validation=QSpinBox()
    s.validation.setRange(0,90)
    s.validation.setValue(10)
    s.validation.setSuffix(' %')
    s.label_val=QLabel()
    s.map_info=QLabel()
    s.map_info.setWordWrap(True)
    s.map_info.setTextFormat(Qt.PlainText)
    s.map_info.setStyleSheet('color:#215cc5')
    w.split_group.layout().addRow(s.label_val,s.validation)
    w.numpy_group.layout().addRow(s.map_info)
    from PySide6.QtWidgets import QMenu,QStyle,QLineEdit
    s.array_headers=None
    s.shape_info=QLabel()
    s.shape_info.setTextFormat(Qt.PlainText)
    s.shape_info.setWordWrap(True)
    s.shape_info.setStyleSheet('color:#08796c;font-weight:600')
    w.numpy_group.layout().addRow(s.shape_info)
    s.key_menus=[]
    for field in (w.numpy_x_key_input,w.numpy_y_key_input):
        menu=QMenu(field)
        action=field.addAction(field.style().standardIcon(QStyle.SP_ArrowDown),QLineEdit.TrailingPosition)
        action.triggered.connect(lambda checked=False,f=field,m=menu:m.popup(f.mapToGlobal(f.rect().bottomLeft())))
        menu.triggered.connect(lambda a,f=field:choose_key(f,a.data()))
        s.key_menus.append(menu)
        field.textChanged.connect(lambda *_:selection_changed(s))
    w.numpy_channel_check.toggled.connect(lambda *_:selection_changed(s))
    from PySide6.QtWidgets import QPushButton
    s.gap=QSpinBox()
    s.gap.setRange(0,100000)
    s.gap_label=QLabel()
    w.split_group.layout().addRow(s.gap_label,s.gap)
    s.builder=QPushButton()
    w.numpy_group.layout().addRow(s.builder)
    from ui.window_builder import launch
    s.builder.clicked.connect(lambda:launch(s))
    s.gap.valueChanged.connect(lambda *_:sync(s))
    w.split_mode_combo.currentIndexChanged.connect(lambda *_:sync(s))
    s.list.currentRowChanged.connect(lambda *_:sync(s))
    s.predefined=False
    w.source_combo.currentIndexChanged.connect(lambda *_:probe(s))
    s.validation.valueChanged.connect(lambda *_:sync(s))
    w.maxsamples_spin.valueChanged.connect(lambda *_:sync(s))
    s.counts={}
    def change_builtin(*_):
        if w.source_combo.currentIndex()!=2:return
        s.clear_preview()
        sync(s)
        from ui.sample_shape import detect
        from ui.update_model_canvas import update_model_canvas
        mods=w.workflow.modules
        if mods and mods[0].name=='Input' and getattr(mods[0],'follow_sample',False):
            mods[0].params=detect(w)
            update_model_canvas(w)
    from training.data.vision import DATASETS, cache_archive
    from PySide6.QtWidgets import QFileDialog
    offline=s.action('Import CIFAR-10 binary archive…','导入 CIFAR-10 二进制压缩包…',lambda:import_archive())
    w.builtin_group.layout().addRow(offline)
    offline.hide()
    def import_archive():
        path,_=QFileDialog.getOpenFileName(w,'CIFAR-10', '', 'CIFAR-10 (*.tar.gz)')
        if not path:return
        def ready(_,error):
            offline.setEnabled(True)
            if error:
                s.notice.setText('无法导入，请检查官方压缩包和缓存目录。' if s.zh else 'Check the official binary archive and cache directory.')
                return
            w.builtin_dataset_combo.setCurrentText('CIFAR-10')
            change_builtin()
            s.notice.setText('已缓存 CIFAR-10' if s.zh else 'CIFAR-10 cached')
        offline.setEnabled(False)
        s.jobs.launch('archive',lambda:cache_archive(path),ready)
    def dataset_changed(*_):
        offline.setVisible(w.builtin_dataset_combo.currentText()=='CIFAR-10')
        if s.task=='multiclass' and w.source_combo.currentIndex()==2:
            s.size.setValue(DATASETS[w.builtin_dataset_combo.currentText()][2])
        change_builtin()
    w.builtin_dataset_combo.currentIndexChanged.connect(dataset_changed)
    w.builtin_format_combo.currentIndexChanged.connect(change_builtin)
    w.source_combo.currentIndexChanged.connect(dataset_changed)
    sync(s)


def translate(s):
    w=s.w
    s.gap.setToolTip("仅应用于软件创建的划分。已有独立测试集需自行隔离。" if s.zh else "Applies only to boundaries created here. Check gaps in supplied folds separately.")
    s.gap_label.setText("按时间划分时隔离的样本数" if s.zh else "Temporal gap (samples)")
    s.builder.setText("从 CSV 创建时间窗口…" if s.zh else "Build time windows from CSV…")
    s.label_val.setText('从训练池划出验证集' if s.zh else 'Validation from training pool')
    for field,key in [(w.numpy_x_key_input,'x_train'),(w.numpy_y_key_input,'y_train')]:
        field.setPlaceholderText(('自动识别或输入 ' if s.zh else 'Auto-detect or enter ')+key)
    sync(s)
    selection_changed(s,apply=False)


def choose_key(field,key):
    field.setText(key)
    field.setModified(True)


def selection_changed(s,apply=True):
    from ui.sample_shape import selected_array,describe_shape
    import zipfile
    w=s.w
    s.shape_info.clear()
    if w.source_combo.currentIndex()!=1 or not w.numpy_x_files:return
    if apply:
        s.jobs.jobs.pop('preview',None)
        s.clear_preview()
        s.notice.clear()
        if s.array_headers:
            headers=s.array_headers[1]
            x,y=(f.text().strip() for f in (w.numpy_x_key_input,w.numpy_y_key_input))
            try:pairs=resolve_pairs(headers,x,y) if x and y else {}
            except ValueError:pairs={}
            s.predefined='train' in pairs
            s.counts={k:headers[a][0][0] for k,(a,b) in pairs.items()}
            s.refresh()
            sync(s)
    try:
        data=selected_array(w)
        if not data:raise ValueError()
        key,raw,dtype,shape=data
        params=describe_shape(shape)
    except (ValueError,TypeError,KeyError,IndexError,OSError,EOFError,RuntimeError,zipfile.BadZipFile):
        s.shape_info.setText('请选择有效的 X 数组，输入尺寸尚未载入。' if s.zh else 'Select a valid X array to load the input dimensions.')
        return
    dims=' × '.join(map(str,shape))
    fmt=params['output_format']
    if s.zh:fmt={'image':'图像','sequence':'序列','feature_vector':'特征向量'}[fmt]
    text=f'{key}  {raw}  ·  {dtype}  →  Input  ·  {fmt}  {dims}'
    mods=w.workflow.modules
    if mods and mods[0].name=='Input' and mods[0].params!=params:
        if apply and getattr(mods[0],'follow_sample',False):
            from ui.update_model_canvas import update_model_canvas
            mods[0].params=params
            update_model_canvas(w)
        elif not getattr(mods[0],'follow_sample',False):
            text+=('  ·  已保留手动尺寸' if s.zh else '  ·  Manual dimensions retained')
    s.shape_info.setText(text)


def sync(s):
    w=s.w
    idx=w.source_combo.currentIndex()
    builtin=idx==2
    bound=builtin or (idx==1 and s.predefined)
    for field in [w.split_train_spin,w.split_val_spin,w.split_test_spin,w.split_mode_combo]:
        field.setEnabled(not bound and idx!=5)
    from training.data.vision import DATASETS
    counts={'train':DATASETS[w.builtin_dataset_combo.currentText()][1],'test':10000} if builtin else s.counts
    s.validation.setEnabled(bound and 'val' not in counts)
    s.label_val.setEnabled(s.validation.isEnabled())
    temporal=w.split_mode_combo.currentIndex()==1 or s.task=='forecasting'
    s.gap.setEnabled(temporal and idx in (0,1,3) and (not bound or ('val' not in counts and s.validation.value()>0)))
    if not bound:return
    n=counts.get('train',0)
    n=min(n,w.maxsamples_spin.value() or n)
    v=counts.get('val',round(n*s.validation.value()/100))
    sizes=[n if 'val' in counts else n-v,v,counts.get('test',0)]
    if s.gap.isEnabled():sizes[0]=max(0,sizes[0]-s.gap.value())
    titles=['训练','验证','测试'] if s.zh else ['Train','Validation','Test']
    s.split.setText('    '.join(f'{k} {v:,}' for k,v in zip(titles,sizes)))
    for i,c in enumerate(sizes):
        s.pieces[i].setVisible(c>0)
        s.bar.layout().setStretch(i,c)


def probe(s):
    w=s.w
    s.jobs.jobs.pop('probe',None)
    s.jobs.jobs.pop('preview',None)
    s.predefined=False
    s.counts={}
    s.map_info.clear()
    s.array_headers=None
    s.shape_info.clear()
    for menu in s.key_menus:menu.clear()
    s.clear_preview()
    s.refresh()
    sync(s)
    if w.source_combo.currentIndex()!=1:return
    fields=(w.numpy_x_key_input,w.numpy_y_key_input)
    for f in fields:
        f.clear()
        f.setModified(False)
        f.setCompleter(None)
    if len(w.numpy_x_files)!=1 or w.numpy_y_files or Path(w.numpy_x_files[0]).suffix.lower()!='.npz':
        selection_changed(s)
        return
    file=w.numpy_x_files[0]
    def ready(headers,error):
        if error:
            s.notice.setText(error)
            return
        if w.numpy_x_files!=[file]:return
        s.array_headers=headers
        headers=headers[1]
        if 'qs_series' in headers:
            w.numpy_channel_check.setChecked(False)
            w.numpy_normalize_combo.setCurrentIndex(1)
            w.numpy_label_tf_combo.setCurrentIndex(0)
            w.maxsamples_spin.setValue(0)
            w.split_mode_combo.setCurrentIndex(1)
            headers={k:v for k,v in headers.items() if k.startswith(('x_','y_'))}
        for menu in s.key_menus:
            for name,(shape,dtype) in headers.items():
                menu.addAction(f"{name.replace('&','&&')}  ·  {shape}  ·  {dtype}").setData(name)
        for f in fields:
            c=QCompleter(list(headers),f)
            c.setCaseSensitivity(Qt.CaseInsensitive)
            f.setCompleter(c)
        s.map_info.setText('\n'.join(f'{k}  ·  {v[0]}  ·  {v[1]}' for k,v in list(headers.items())[:12]))
        try:pairs=resolve_pairs(headers)
        except ValueError as exc:
            selection_changed(s)
            s.notice.setText('请选择输入和标签数组。' if s.zh else 'Choose the input and target arrays.')
            return
        s.predefined='train' in pairs
        s.counts={k:headers[a][0][0] for k,(a,b) in pairs.items()}
        for field,key in zip(fields,pairs.get('train',pairs.get(''))):
            if not field.isModified() and not field.text():field.setText(key)
        selection_changed(s)
        if tuple(f.text().strip() for f in fields)!=pairs.get('train',pairs.get('')):return
        s.notice.setText(('已识别数据划分' if s.zh else 'File splits detected') if s.predefined else ('已识别输入和标签' if s.zh else 'Input and target detected'))
    def read_headers():
        stat=Path(file).stat()
        return ((str(Path(file)),stat.st_size,stat.st_mtime_ns),inspect_npz(file))
    s.jobs.launch('probe',read_headers,ready)