from pathlib import Path
from copy import deepcopy
import json
from PySide6.QtCore import Qt,QTimer,QPointF
from PySide6.QtGui import QPainter,QColor,QPen,QShortcut
from PySide6.QtWidgets import (QWidget,QHBoxLayout,QVBoxLayout,QLabel,QFrame,QToolBar,QSizePolicy,
    QPushButton,QListWidget,QComboBox,QScrollArea,QGraphicsView,QMessageBox,QLineEdit,QSpinBox,
    QTableWidget,QTableWidgetItem,QHeaderView,QSplitter,QFileDialog,QFormLayout)
from core.tasks import TASKS,CE,REG,NAMES,template
from core.training_plan import workflow_to_dict,workflow_from_dict
from ui.update_model_canvas import update_model_canvas
from ui.build_sample_input_page import collect_data_source_params
from ui.build_input_definition_page import collect_input_definition_params
from ui.build_training_params_page import collect_training_params

def label(text='',style=''):
    w=QLabel(text)
    w.setObjectName(style)
    w.setWordWrap(True)
    return w

def group(*items,vertical=False,surface=False):
    box=QFrame()
    layout=(QVBoxLayout if vertical else QHBoxLayout)(box)
    layout.setSpacing(12)
    if surface:
        box.setObjectName('surface')
        layout.setContentsMargins(22,20,22,20)
    else: layout.setContentsMargins(0,0,0,0)
    for item in items:
        if item is None: layout.addStretch()
        else:layout.addWidget(item)
    return box

def button(text,fn,primary=False):
    b=QPushButton(text)
    if primary:b.setObjectName('primary')
    b.clicked.connect(lambda:fn())
    return b

class Canvas(QGraphicsView):
    def __init__(self,scene):
        super().__init__(scene)
        self.setTransformationAnchor(self.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(self.DragMode.ScrollHandDrag)
        self.setResizeAnchor(self.ViewportAnchor.AnchorViewCenter)
    def drawBackground(self,p,r):
        p.fillRect(r,QColor('#f8faff'))
        p.setPen(QPen(QColor('#dce5f2'),1.8))
        step=24 if self.transform().m11()>.45 else 48
        p.drawPoints([QPointF(x,y) for x in range(int(r.left()//step)*step,int(r.right())+1,step)
                           for y in range(int(r.top()//step)*step,int(r.bottom())+1,step)])
    def zoom(self,k):
        current=self.transform().m11()
        k=min(4,max(.15,current*k))/current
        self.scale(k,k)
        self.percent.setText(f'{round(current*k*100)}%')
    def wheelEvent(self,e):
        if e.modifiers() & Qt.ControlModifier:self.zoom(1.15 if e.angleDelta().y()>0 else 1/1.15)
        else:super().wheelEvent(e)

class Studio:
    def __init__(self,w):
        self.w=w
        self.zh=False
        self.words=[]
        self.history=[]
        self.future=[]
        self.previous=[]
        self.dirty=False
        self.replaying=False
        self.tabs=w.workflow_tabs
        self.canvas=w.model_canvas
        w.setStyleSheet(Path(__file__).with_name('theme.qss').read_text('utf8'))
        w.resize(1440,900)
        bar=w.findChild(QToolBar)
        anchor=bar.actions()[0]
        bar.insertWidget(anchor,label('QUANTSTUDIO','brand'))
        self.name=label('Untitled','muted')
        self.name.setSizePolicy(QSizePolicy.Expanding,QSizePolicy.Preferred)
        bar.insertWidget(anchor,self.name)
        w.log_dock.setMinimumHeight(100)
        w.log_dock.hide()
        w.properties_dock.hide()
        self.logs=self.action('Run log','运行日志',lambda:w.log_dock.setVisible(not w.log_dock.isVisible()))
        w.statusBar().addPermanentWidget(self.logs)
        self.launch=self.action('Start training','开始训练',w._start_training,True)
        w.statusBar().addPermanentWidget(self.launch)
        self.tasks()
        self.model()
        self.forms()
        from ui.binding import install
        install(self)
        self.tabs.currentChanged.connect(self.navigate)
        self.navigate(0)
        w.project_save_action.setShortcut('Ctrl+S')
        w.project_load_action.setShortcut('Ctrl+O')
        for key,fn in [('Ctrl+Z',lambda:self.rewind(False)),('Ctrl+Y',lambda:self.rewind(True)),('Ctrl+0',self.fit)]:
            shortcut=QShortcut(key,w.model_design_page)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(fn)
        self.refresh()

    def word(self,w,en,cn):
        self.words.append((w,en,cn))
        w.setText(en)
        return w

    def title(self,en,cn,style='heading'):
        return self.word(label('',style),en,cn)

    def action(self,en,cn,fn,primary=False):
        return self.word(button(en,fn,primary),en,cn)

    def translate(self):
        w=self.w
        self.zh=w.language_selector.currentData()=='zh_CN'
        from core.version import VERSION
        w.setWindowTitle(f'QuantStudio v{VERSION}   /   Neural Network Studio')
        for i,(en,cn) in enumerate(zip(['Task Definition','Sample Input','Inputs & Labels','Model Design','Training Parameters','Training & Results','Inference'],
                ['任务定义','样本输入','输入与标签','模型设计','训练参数','训练与结果','推理'])):
            self.tabs.setTabText(i,cn if self.zh else en.replace('&','&&'))
        for obj,en,cn in self.words:obj.setText(cn if self.zh else en)
        for i,spec in enumerate(TASKS.values()):self.list.item(i).setText(spec[int(self.zh)])
        for i,v in enumerate(['轮次','更新步数','已处理样本','训练与验证秒数'] if self.zh else ['Epoch','Global step','Samples processed','Train + validation (s)']):
            w.progress_axis.setItemText(i,v)
        w.speed_button.setText('训练性能' if self.zh else 'Performance')
        w.rebind_button.setText('选择原始数据…' if self.zh else 'Choose data…')
        w.forward_button.setText('导出前向模型' if self.zh else 'Export forward model')
        self.grad.setItemText(4,'关闭' if self.zh else 'Off')
        from ui.binding import translate
        translate(self)
        from ui.build_inference_page import retranslate_inference_page
        retranslate_inference_page(w)
        from ui.events import redraw
        redraw(w)
        self.search.setPlaceholderText('搜索模块' if self.zh else 'Search layers')
        w.module_tree.expandToDepth(0)
        w._update_module_item_states()
        self.refresh()
        self.update_task()

    @property
    def task(self):return list(TASKS)[max(0,self.list.currentRow())]

    def tasks(self):
        self.list=QListWidget()
        self.list.addItems([s[0] for s in TASKS.values()])
        self.list.setCurrentRow(0)
        self.list.setMinimumWidth(255)
        self.loss=QComboBox()
        self.caption=label('','heading')
        self.contract=label()
        self.metric=label()
        self.preset=QComboBox()
        self.preset.addItems(NAMES)
        self.preset.setCurrentIndex(1)
        self.size=QSpinBox()
        self.size.setRange(1,100000)
        self.size.setValue(10)
        self.inputs=QSpinBox()
        self.inputs.setRange(1,100000)
        self.inputs.setValue(8)
        self.guide=label('','muted')
        left=group(self.title('PREDICTION TASK','预测任务','eyebrow'),self.list,vertical=True,surface=True)
        form=QFormLayout()
        form.setSpacing(15)
        for a,b,v in [('Loss function','损失函数',self.loss),('Output shape','输出形状',self.contract),
                      ('Metrics','评估指标',self.metric),('Architecture','网络模板',self.preset),
                      ('Classes / outputs','类别或输出数',self.size),('MLP features','MLP 特征数',self.inputs)]:
            form.addRow(self.title(a,b,'muted'),v)
        from PySide6.QtWidgets import QCheckBox
        self.probability=self.word(QCheckBox(),'Include Softmax / Sigmoid in template','在模板中加入 Softmax / Sigmoid')
        form.addRow(self.probability)
        fields=QWidget()
        fields.setLayout(form)
        from ui.preview import Pipeline
        self.pipeline=Pipeline(self)
        self.probability.toggled.connect(lambda *_:self.pipeline.update())
        self.preset.currentIndexChanged.connect(lambda *_:self.pipeline.update())
        self.inputs.valueChanged.connect(lambda *_:self.pipeline.update())
        self.size.valueChanged.connect(lambda *_:self.pipeline.update())
        right=group(self.title('MODEL CONTRACT','模型约定','eyebrow'),self.caption,self.guide,self.pipeline,fields,None,
             group(self.action('Build template','创建模板',self.apply_template),None,
                   self.action('Choose samples  →','选择样本  →',lambda:self.tabs.setCurrentIndex(1),True)),vertical=True,surface=True)
        layout=QHBoxLayout(self.w.task_page)
        layout.setContentsMargins(24,22,24,22)
        layout.setSpacing(20)
        layout.addWidget(left,2)
        right_area=QScrollArea()
        right_area.setWidgetResizable(True)
        right_area.setWidget(right)
        layout.addWidget(right_area,5)
        self.list.currentRowChanged.connect(self.choose_task)
        self.loss.currentTextChanged.connect(self.sync_loss)
        self.choose_task()

    def choose_task(self,*_):
        spec=TASKS[self.task]
        self.loss.blockSignals(True)
        self.loss.clear()
        self.loss.addItems(spec[2])
        self.loss.blockSignals(False)
        index={'multiclass':1,'forecasting':4,'sequence_labeling':3,'segmentation':1,
               'denoising':1,'reconstruction':1,'anomaly_detection':1}.get(self.task,0)
        self.preset.setCurrentIndex(index)
        self.size.setValue(10 if self.task=='multiclass' else 1 if self.task in ('regression','binary','reconstruction','anomaly_detection','denoising') else 3)
        self.size.setEnabled(self.task not in ('regression','binary','reconstruction','anomaly_detection','denoising'))
        self.preset.setEnabled(self.task not in ('sequence_labeling','segmentation','denoising','reconstruction','anomaly_detection'))
        self.update_task()
        if hasattr(self,'summary'):self.sync_loss()

    def sync_loss(self,*_):
        mods=self.w.workflow.modules
        if not mods or not self.loss.currentText():return
        from core.workflow import WorkflowModule
        new=deepcopy(mods)
        if new[-1].name in [CE,*REG]:
            if new[-1].name==self.loss.currentText() and self.task in ('multiclass','regression'):return
            new.pop()
        if new and new[-1].name=='Output' and self.task in ('multiclass','regression'):
            new.append(WorkflowModule(self.loss.currentText(),dict(reduction='mean')))
        if new!=mods:
            mods[:]=new
            update_model_canvas(self.w)

    def update_task(self):
        s=TASKS[self.task]
        self.probability.setVisible(self.task in ('multiclass','segmentation','sequence_labeling','binary','multilabel'))
        self.caption.setText(s[int(self.zh)])
        self.contract.setText(s[3])
        self.metric.setText(s[4])
        self.guide.setText(('保留现有网络。创建模板将替换画布，可撤销。' if self.zh else
            'Keep your current network or start with a template. You can undo a template change.'))
        self.w.task_type_label.setText(s[int(self.zh)])
        if hasattr(self,"summary"):self.w._update_module_item_states()
        self.pipeline.update()

    def apply_template(self):
        from ui.sample_shape import detect
        params=detect(self.w)
        if self.w.source_combo.currentIndex()==1 and self.w.numpy_x_files and not params:
            tip='请先在样本输入页选择有效的 X 数组。' if self.zh else 'Select a valid X array in Sample Input first.'
            self.guide.setText(tip)
            self.w.statusBar().showMessage(tip)
            return
        proposed=template(self.preset.currentIndex(),self.task,self.loss.currentText(),self.size.value(),self.inputs.value(),self.probability.isChecked())
        if params and self.w.source_combo.currentIndex()!=4:
            if proposed[0].params['output_format']!=params['output_format']:
                zh=self.zh
                fmt=params['output_format']
                text=(f'样本格式为 {fmt}，请选用匹配的模板，或在画布手动添加 Input。' if zh else
                      f'Samples use {fmt}. Choose a compatible template or add Input manually.')
                self.guide.setText(text)
                self.w.statusBar().showMessage(text)
                return
            proposed[0].params=params
        proposed[0].follow_sample=True
        self.w.workflow.modules[:]=proposed
        if self.w.source_combo.currentIndex()==5 and self.recipe:
            from training.data.events import parse
            r=parse(self.recipe)
            self.w.workflow.modules[0].params.update(in_channels=len(r["inputs"]["channels"]),seq_len=r["window"]["length"])
        update_model_canvas(self.w)
        self.tabs.setCurrentIndex(3)
        QTimer.singleShot(0,self.fit)

    def model(self):
        w=self.w
        c=self.canvas
        self.search=QLineEdit()
        self.search.textChanged.connect(self.filter)
        split=w.model_design_splitter
        w.module_tree.setParent(None)
        self.library=group(self.search,w.module_tree,vertical=True)
        split.insertWidget(0,self.library)
        split.setSizes([210,900])
        c.percent=button('100%',lambda:c.zoom(1/c.transform().m11()))
        nav=group(self.action('Template','模板',lambda:self.tabs.setCurrentIndex(0)),
            self.action('Undo','撤销',lambda:self.rewind(False)),self.action('Redo','重做',lambda:self.rewind(True)),
            self.action('Check','自检',self.check),None,button('−',lambda:c.zoom(.8)),c.percent,button('+',lambda:c.zoom(1.25)),
            self.action('Fit','适应',self.fit),self.action('Inspector','检查器',lambda:w.properties_dock.setVisible(not w.properties_dock.isVisible())))
        nav.setFixedHeight(38)
        w.model_design_page.layout().insertWidget(0,nav)
        form=w.properties_panel.layout()
        form.setRowVisible(w.param_input,False)
        self.summary=label()
        self.summary.setMinimumWidth(200)
        form.insertRow(1,self.summary)
        form.setRowVisible(w.workflow_summary,False)
        form.setRowVisible(w.summary_button,False)
        form.setRowVisible(w.train_button,False)
        self.edit=self.action('Edit parameters','编辑参数',self.edit_selected)
        form.insertRow(2,self.edit)
        w.model_canvas_scene.selectionChanged.connect(self.selection)

    def filter(self,text):
        tree=self.w.module_tree
        for i in range(tree.topLevelItemCount()):
            group=tree.topLevelItem(i)
            for j in range(group.childCount()):
                item=group.child(j)
                item.setHidden(text.lower() not in item.text(0).lower())
            group.setHidden(all(group.child(j).isHidden() for j in range(group.childCount())))
            if text:group.setExpanded(True)

    def selection(self):
        from ui.module_parameter_summary import get_module_summary
        from ui.canvas_update.format_shape import format_shape
        from core.shape_inference.propagation import get_output_shape
        w=self.w
        items=w.model_canvas_scene.selectedItems()
        self.selected=next((x for x in items if hasattr(x,'module')),None)
        QTimer.singleShot(0,w._update_module_item_states)
        self.edit.setEnabled(bool(self.selected))
        if self.selected:
            i=self.selected.index
            m=self.selected.module
            w.property_name.setText(m.name)
            try:
                prev=get_output_shape(w,i-1) if i else None
                out=get_output_shape(w,i)
                value=get_module_summary(m,prev.channels if prev else None)
                self.summary.setText(f'{format_shape(prev) if prev else "X"}   →   {format_shape(out)}\n\n'+value.replace(', ','\n'))
            except Exception as e:self.summary.setText(str(e))
        else:
            w.property_name.setText('—')
            self.summary.setText('')

    def focus_error(self,message):
        self.tabs.setCurrentIndex(3)
        w=self.w
        w.properties_dock.show()
        scene=self.canvas.scene()
        scene.clearSelection()
        items=sorted((a for a in scene.items() if hasattr(a,'module')),key=lambda a:a.index)
        target='Input' if message.startswith('Input expects') else 'Softmax' if 'Softmax' in message else 'Linear'
        item=next((a for a in reversed(items) if a.module.name==target),items[-1] if items else None)
        if item:
            item.setSelected(True)
            self.canvas.centerOn(item)
        self.summary.setWordWrap(True)
        self.summary.setText(message)

    def edit_selected(self):
        from ui.module_parameter_editor import edit_module
        if self.selected and edit_module(self.w,self.selected.module):update_model_canvas(self.w)

    def fit(self):
        c=self.canvas
        if self.w.workflow.modules:
            c.fitInView(c.sceneRect(),Qt.KeepAspectRatio)
            c.zoom(1)

    def record(self):
        mods=self.w.workflow.modules
        QTimer.singleShot(0,self.w._update_module_item_states)
        if self.previous!=mods:
            self.dirty=True
            if not self.replaying:
                self.history.append(self.previous)
                self.history=self.history[-80:]
                self.future.clear()
            self.previous=deepcopy(mods)
            self.name.setText('   ·   '+str(len(mods))+(' 个模块' if self.zh else ' layers')+'   •')
            QTimer.singleShot(0,self.refresh)

    def rewind(self,redo):
        a,b=(self.future,self.history) if redo else (self.history,self.future)
        if a:
            b.append(deepcopy(self.w.workflow.modules))
            self.w.workflow.modules[:]=a.pop()
            self.replaying=True
            try:update_model_canvas(self.w)
            finally:self.replaying=False

    def check(self):
        from core.model_builder import build_model
        from core.check_workflow_sequence import is_valid_connection
        mods=self.w.workflow.modules
        try:
            for a,b in zip(mods,mods[1:]):
                if not is_valid_connection(a.name,b.name):raise ValueError(a.name+' → '+b.name)
            from core.output_spec import describe
            spec=describe(dict(workflow=workflow_to_dict(self.w.workflow),task=self.task,loss=self.loss.currentText()))
            net,_=build_model(self.w.workflow)
            count=sum(p.numel() for p in net.parameters())
            msg=f'✓   {count:,} '+('个参数' if self.zh else 'trainable parameters')+' · Output '+spec['domain']
        except Exception as e:msg=str(e)
        self.summary.setText(msg)
        if not msg.startswith(chr(10003)):
            for item in sorted((a for a in self.canvas.scene().items() if hasattr(a,"module")),key=lambda a:a.index):
                if item.state=="warning" or item.toolTip():
                    self.canvas.centerOn(item)
                    item.setSelected(True)
                    break
        self.w.statusBar().showMessage(msg)
        self.w.log_view.appendPlainText(msg)

    def navigate(self,i):
        w=self.w
        w.properties_dock.setVisible(i==3 and w.width()>=1250)
        self.launch.setVisible(i in (3,4))
        self.refresh()

    def forms(self):
        w=self.w
        self.split=label()
        self.plan=label()
        self.preview=QTableWidget()
        self.preview.setAlternatingRowColors(True)
        self.preview.setMinimumHeight(155)
        self.fields=QTableWidget(0,4)
        self.fields.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.fields.setHorizontalHeaderLabels(['Field','Type','Example','Role'])
        self.fields.verticalHeader().setSectionsMovable(True)
        self.notice=label('','muted')
        self.pieces=[]
        for color in ('#215cc5','#199982','#e4aa54'):
            piece=QFrame()
            piece.setFixedHeight(10)
            piece.setStyleSheet('background:'+color+';border-radius:3px')
            self.pieces.append(piece)
        self.bar=group(*self.pieces)
        self.bar.layout().setSpacing(3)
        sample=group(self.title('Dataset overview','数据概览'),self.split,self.bar,
            self.action('Preview samples','样本预览',self.load_preview),self.notice,self.preview,
            self.action('Inputs && Labels  →','输入与标签  →',lambda:self.tabs.setCurrentIndex(2),True),vertical=True,surface=True)
        binding=group(self.title('Field mapping','字段映射'),self.title('Preview a table, then assign roles. Drag row numbers to reorder.','预览表格后指定角色，拖动行号调整顺序。','muted'),self.fields,
            self.action('Apply fields','应用字段',self.bind_fields),
            self.action('Model design  →','模型设计  →',lambda:self.tabs.setCurrentIndex(3),True),vertical=True,surface=True)
        from PySide6.QtWidgets import QCheckBox
        self.flush=self.word(QCheckBox(),'CPU · Flush subnormal values','CPU · 极小浮点数按零处理')
        self.flush.setChecked(True)
        self.grad=QComboBox()
        self.grad.addItems(['1','5','10','20','Off'])
        self.live=self.word(QCheckBox(),'Live batch charts','实时批次曲线')
        self.live.setChecked(True)
        self.w.maxsamples_spin.setValue(0)
        training=group(self.title('Training plan','训练计划'),self.plan,
            self.title('Performance','训练性能','eyebrow'),self.flush,
            self.title('Gradient monitoring interval (batches)','梯度监测间隔（批次）','muted'),self.grad,self.live,None,
            self.action('Check model','检查模型',self.check),vertical=True,surface=True)
        for page,aside in ((w.sample_input_page,sample),(w.input_definition_page,binding),(w.training_params_page,training)):
            content=QWidget()
            content.setLayout(page.layout())
            area=QScrollArea()
            area.setWidgetResizable(True)
            area.setWidget(content)
            split=QSplitter()
            split.addWidget(area)
            split.addWidget(aside)
            split.setSizes([740,490])
            QVBoxLayout(page).addWidget(split)
        for obj in [w.split_train_spin,w.split_val_spin,w.split_test_spin,w.batch_size_spin,w.epochs_spin,w.learning_rate_spin,w.early_stop_spin]:
            obj.valueChanged.connect(self.refresh)
        w.optimizer_combo.currentIndexChanged.connect(self.refresh)
        w.source_combo.currentIndexChanged.connect(self.clear_preview)
        from PySide6.QtWidgets import QCheckBox
        self.remember=self.word(QCheckBox(),"Remember file bindings on this device","\u4ec5\u5728\u672c\u673a\u8bb0\u4f4f\u6587\u4ef6\u7ed1\u5b9a")
        w.sample_input_page.findChild(QScrollArea).widget().layout().insertWidget(1,self.remember)
        w.source_status_label.hide()
        self.recipe=None
        w.source_combo.addItems(["Demo","Event recipe (JSON)"])
        self.recipe_button=self.action("Open event recipe","\u8bfb\u53d6\u4e8b\u4ef6\u914d\u65b9",self.open_recipe)
        w.sample_input_page.findChild(QScrollArea).widget().layout().insertWidget(2,self.recipe_button)
        w.source_combo.currentIndexChanged.connect(lambda i:self.recipe_button.setVisible(i==5))
        w.optimizer_combo.addItem("AdamW")
        w.source_combo.setCurrentIndex(4)
        w.maxsamples_spin.setValue(0)
        self.selected=None
        self.edit.setEnabled(False)

    def open_recipe(self):
        path=QFileDialog.getOpenFileName(self.w,"Recipe","","JSON (*.json)")[0]
        if not path:return
        try:
            from training.data.events import parse
            r=parse(path)
            self.recipe=path
            self.list.setCurrentRow(list(TASKS).index("multilabel"))
            self.preset.setCurrentIndex(3)
            self.size.setValue(len(r["target"]["classes"]))
            self.load_preview()
        except Exception as e:self.notice.setText(str(e))

    def clear_preview(self,*_):
        if hasattr(self,'jobs'):
            self.jobs.jobs.pop('preview',None)
        self.preview.setRowCount(0)
        self.fields.setRowCount(0)
        self.notice.setText('')

    def refresh(self,*_):
        if not hasattr(self,'plan'):return
        w=self.w
        ratios=[s.value() for s in (w.split_train_spin,w.split_val_spin,w.split_test_spin)]
        for i,v in enumerate(ratios):
            self.bar.layout().setStretch(i,v)
            self.pieces[i].setVisible(v>0)
        names=['训练','验证','测试'] if self.zh else ['Train','Validation','Test']
        self.split.setText('    '.join(f'{n} {v}%' for n,v in zip(names,ratios)))
        self.split.setStyleSheet('color:'+('#087763' if sum(ratios)==100 else '#b42318'))
        options=collect_training_params(w)
        names=['优化器','学习率','批大小','轮数','随机种子'] if self.zh else ['Optimizer','Learning rate','Batch size','Epochs','Seed']
        self.plan.setText('\n\n'.join(f'{n}      {options[k]}' for n,k in zip(names,['optimizer','learning_rate','batch_size','epochs','seed']))+'\n\n'+
            '\n'.join(f'{k}    {v}' for k,v in options['extended_params'].items()))

        if hasattr(self,"counts"):
            from ui.binding import sync
            sync(self)

    def source(self):
        d=collect_data_source_params(self.w)
        d.update(collect_input_definition_params(self.w))
        d['task']=self.task
        d['preserve']=True
        d['validation_ratio']=self.validation.value()/100
        d['remember']=self.remember.isChecked()
        if d['source']=='events':
            if not self.recipe or self.task!="multilabel":raise ValueError("Select a multilabel event recipe")
            d["recipe"]=self.recipe
        if d['source']=='demo':
            d['outputs']=self.size.value()
            from core.model_builder import _sample_input
            from core.shape_inference.propagation import get_output_shape
            if self.w.workflow.modules:
                d['shape']=list(_sample_input(get_output_shape(self.w,0)).shape[1:])
            else:
                d['shape']=[[self.inputs.value()],[1,28,28],[1,28,28],[1,32],[1,32],[1,32],[1,32]][self.preset.currentIndex()]
        if self.task not in ('multiclass','binary'):d['stratify']=False
        if self.task=='forecasting':d['split_mode']='temporal'
        if d.get('split_mode')=='temporal' and hasattr(self,'gap'):
            d['temporal_gap']=self.gap.value() if self.gap.isEnabled() else 0
        return d

    def load_preview(self):
        from training.data.base import load_bundle
        import numpy as np
        try:
            d=self.source()
            if d['source'] in ('csv','parquet'):
                from training.data.tables import frame
                df=frame(d)
                self.fields.setRowCount(len(df.columns))
                for i,k in enumerate(df.columns):
                    for j,v in enumerate([k,df[k].dtype,df[k].iloc[0]]):
                        item=QTableWidgetItem(str(v))
                        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                        self.fields.setItem(i,j,item)
                    field=QComboBox()
                    field.addItems(['X','Y','Ignore'])
                    field.setCurrentIndex(int(i==len(df.columns)-1))
                    self.fields.setCellWidget(i,3,field)
                self.table(df.head(25).values,list(df.columns))
                self.notice.setText(f'{len(df)} × {len(df.columns)}')
                return
            self.jobs.launch("preview",lambda:load_bundle(d),self.show_preview)
        except Exception as e:self.notice.setText(str(e)[:200])

    def show_preview(self,bundle,error):
        import numpy as np
        if error:
            from ui.events import clean
            self.notice.setText(clean(self.w,error))
            return
        try:
            x,y=bundle.train_X,bundle.train_y
            self.notice.setText(f'X {x.shape}     Y {y.shape}     {bundle.meta.split["counts"]}')
            if x.ndim==4 and x.shape[1] in (1,3) and self.task=='multiclass':
                from ui.image_diagnostics import preview
                preview(self,bundle)
            else:
                self.table([['  '.join(f'{v:.3g}' for v in a.flatten()[:6]),str(b).strip()[:40]] for a,b in zip(x[:24],y[:24])],['X','Y'])
            self.inputs.setValue(x.shape[1])
            if self.task=='multiclass':self.size.setValue(bundle.meta.num_classes or int(np.max(y))+1)
        except Exception as e:self.notice.setText(str(e)[:200])

    def table(self,rows,cols):
        self.preview.setRowCount(0)
        self.preview.setColumnCount(len(cols))
        self.preview.setRowCount(len(rows))
        self.preview.setHorizontalHeaderLabels(cols)
        for i,row in enumerate(rows):
            for j,value in enumerate(row):self.preview.setItem(i,j,QTableWidgetItem(str(value)))
        self.preview.resizeColumnsToContents()

    def bind_fields(self):
        groups={'X':[],'Y':[],'Ignore':[]}
        for j in range(self.fields.rowCount()):
            i=self.fields.verticalHeader().logicalIndex(j)
            groups[self.fields.cellWidget(i,3).currentText()].append(self.fields.item(i,0).text())
        if not groups['X'] or not groups['Y']:return
        w=self.w
        w.auto_complete_check.setChecked(False)
        w.input_columns_input.setText(','.join(groups['X']))
        w.label_column_input.setText(','.join(groups['Y']))
        self.inputs.setValue(len(groups['X']))
        if self.task in ('multioutput_regression','multilabel'):self.size.setValue(len(groups['Y']))

    def extend(self,plan):
        plan.update(flush_denormal=self.flush.isChecked(),grad_interval=(1,5,10,20,0)[self.grad.currentIndex()],live_batches=self.live.isChecked())
        plan['task']=self.task
        plan['loss']=self.loss.currentText()
        plan['data_source']=self.source()
        modules=plan['workflow']['modules']
        if self.task not in ('multiclass','regression'):
            if len(modules)<2 or modules[-1]['name']!='Output':raise ValueError('End the network at Output')

        elif not modules or modules[-1]['name']!=plan['loss']:
            if modules and modules[-1]['name']=='Flatten':
                raise ValueError('Model Design · Missing classification head. Add Linear → Output → loss.' if self.task=='multiclass' else 'Model Design · Add Linear → Output → loss.')
            raise ValueError('Model Design · Check the final loss against Task Definition')
        from core.check_workflow_sequence import is_valid_connection
        from core.output_spec import describe
        plan['output_spec']=describe(plan)
        for a,b in zip(modules,modules[1:]):
            if not is_valid_connection(a['name'],b['name']):raise ValueError(a['name']+' → '+b['name'])

    def pack(self,data):
        c=self.canvas
        pt=c.mapToScene(c.viewport().rect().center())
        data.update(explicit=self.probability.isChecked(),flush_denormal=self.flush.isChecked(),grad_index=self.grad.currentIndex(),live_batches=self.live.isChecked())
        data.update(task=self.task,loss=self.loss.currentText(),zoom=c.transform().m11(),
                    center=[pt.x(),pt.y()],lists={},last_run_dir=None,
                    advanced=collect_training_params(self.w)['extended_params'])
        data['combos']={k:v for k,v in data['combos'].items() if 'run' not in k and 'infer' not in k}
        data['widgets']={k:v for k,v in data['widgets'].items() if v['kind']!='text'}
        data['rebind']=self.w.source_combo.currentIndex() not in (2,4)
        data.update(temporal_gap=self.gap.value(),validation_ratio=self.validation.value(),outputs=self.size.value(),features=self.inputs.value(),preset=self.preset.currentIndex())
        import re
        if re.search(r'(?i)[a-z]:[\\/]|/(home|users)/',json.dumps(data)):raise ValueError('Remove private paths before saving')

    def unpack(self,data):
        mods=self.w.workflow.modules
        task=data.get('task') or ('regression' if mods and mods[-1].name in REG else 'multiclass')
        self.list.blockSignals(True)
        self.list.setCurrentRow(list(TASKS).index(task))
        self.list.blockSignals(False)
        self.loss.blockSignals(True)
        self.loss.clear()
        self.loss.addItems(TASKS[task][2])
        self.loss.setCurrentText(data.get('loss') or (mods[-1].name if mods else ''))
        self.loss.blockSignals(False)
        self.update_task()
        self.probability.setChecked(data.get('explicit',False))
        self.flush.setChecked(data.get('flush_denormal',False))
        self.grad.setCurrentIndex(data.get('grad_index',0))
        self.live.setChecked(data.get('live_batches',True))
        self.gap.setValue(data.get('temporal_gap',0))
        self.validation.setValue(data.get('validation_ratio',10))
        self.size.setValue(data.get('outputs',10))
        self.inputs.setValue(data.get('features',8))
        self.preset.setCurrentIndex(data.get('preset',1))
        from ui.build_training_params_page import NAME_ROLE,VALUE_ROLE,QListWidgetItem
        self.w.extended_params_list.clear()
        for k,v in data.get("advanced",{}).items():
            if k.startswith("early_stopping"):continue
            item=QListWidgetItem(f"{k} = {v}")
            item.setData(NAME_ROLE,k)
            item.setData(VALUE_ROLE,v)
            self.w.extended_params_list.addItem(item)
        if data.get('rebind'):
            for key in ('data_files','numpy_x_files','numpy_y_files','parquet_files'):setattr(self.w,key,[])
            for key in ('data_file_input','numpy_x_input','numpy_y_input','parquet_file_input','input_columns_input','label_column_input'):
                if hasattr(self.w,key):getattr(self.w,key).clear()
            self.w.log_view.appendPlainText('Rebind local files and columns before training.')
        self.canvas.resetTransform()
        self.canvas.zoom(data.get('zoom',1))
        if 'center' in data:QTimer.singleShot(0,lambda:self.canvas.centerOn(*data['center']))