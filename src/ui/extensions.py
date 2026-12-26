from PySide6.QtWidgets import (QDialog,QFormLayout,QLineEdit,QComboBox,QSpinBox,QDoubleSpinBox,
                               QCheckBox,QDialogButtonBox,QMessageBox)
from core.extensions import params,build,infer
from core.shape_inference.propagation import get_output_shape

def edit(window,module):
    import copy
    d=QDialog(window)
    d.setWindowTitle(module.name)
    form=QFormLayout(d)
    read={}
    fields={}
    choices={'nonlinearity':['tanh','relu'],'activation':['gelu','relu'],
             'approximate':['none','tanh'],'projection':['auto','none','always']}
    for k,v in params(module).items():
        if isinstance(v,bool):
            w=QCheckBox()
            w.setChecked(v)
            read[k]=w.isChecked
        elif k in choices:
            w=QComboBox()
            w.addItems(choices[k])
            w.setCurrentText(v)
            read[k]=w.currentText
        elif k in ('input_size','num_channels','d_model') or v is None or k in ('stride','divisor_override','kernel_size','padding','output_size'):
            w=QLineEdit('' if v is None else str(v).strip('[]'))
            w.setPlaceholderText('Default')
            def value(w=w):
                s=w.text().strip()
                if not s:return None
                if s=='auto':return s
                return [int(a) for a in s.split(',')] if ',' in s else int(s)
            read[k]=value
        elif isinstance(v,float) or k=='dropout':
            w=QDoubleSpinBox()
            w.setDecimals(6)
            w.setRange(0,1 if k in ('dropout','p') else 1000)
            w.setValue(v)
            read[k]=w.value
        else:
            w=QSpinBox()
            w.setRange(1,100000)
            w.setValue(v)
            read[k]=w.value
        fields[k]=w
        form.addRow(k,w)
    from ui.autofill import install
    install(d,window,module,form,fields)
    buttons=QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel)
    buttons.accepted.connect(d.accept)
    buttons.rejected.connect(d.reject)
    form.addRow(buttons)
    while d.exec():
        try:
            trial=copy.copy(module)
            trial.params={k:f() for k,f in read.items()}
            i=next(i for i,m in enumerate(window.workflow.modules) if m is module)
            shape=get_output_shape(window,i-1)
            infer(trial,shape)
            build(trial,shape)
            module.params=trial.params
            return True
        except Exception as e: QMessageBox.warning(d,module.name,str(e))
    return False