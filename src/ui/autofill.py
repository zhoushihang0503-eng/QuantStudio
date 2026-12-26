"""Show a resolved input alongside the stored auto/manual choice."""
from PySide6.QtWidgets import QCheckBox,QLabel,QLineEdit
from core.shape_inference.propagation import get_output_shape
from ui.canvas_update.format_shape import format_shape

KEYS=('in_channels','in_features','input_size','num_channels','num_features','d_model','embed_dim')


def install(dialog,window,module,layout,fields):
    mods=window.workflow.modules
    i=next((k for k,m in enumerate(mods) if m is module),0)
    if not i:return
    zh=window.studio.zh
    try:
        shape=get_output_shape(window,i-1)
        n=shape.channels
        size=format_shape(shape)
    except (ValueError,IndexError,TypeError):
        n=None
        size='待确定' if zh else 'Pending'
    source=f'{i:02} {mods[i-1].name}  →  {size}'
    label=QLabel(source)
    label.setStyleSheet('color:#1654bc;font-weight:600;padding:5px')
    def insert(w):
        if hasattr(layout,'insertRow'):layout.insertRow(0,w)
        else:layout.insertWidget(0,w)
    insert(label)
    for key in KEYS:
        field=fields.get(key)
        if not isinstance(field,QLineEdit):continue
        original=field.text()
        auto=original.lower() in ('','auto','auto-infer','automatic')
        token=original if auto else 'Auto-infer'
        if hasattr(layout,'insertRow'):token='auto'
        control=QCheckBox(('自动读取 ' if zh else 'Auto · ')+key+' = '+(str(n) if n is not None else '?'))
        def toggle(on,field=field,token=token):
            field.setReadOnly(on)
            if on:
                field.setText(token)
                field.setToolTip(source)
            elif n is not None:field.setText(str(n))
        control.toggled.connect(toggle)
        control.setChecked(auto)
        insert(control)
        break
