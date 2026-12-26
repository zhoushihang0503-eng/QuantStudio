from core.check_workflow_sequence import is_valid_connection
from core.module_registry import MODULE_REGISTRY
from core.shape_inference.propagation import get_output_shape

def reason(window,name,index,replace=False):
    modules=window.workflow.modules
    before=modules[index-1].name if index else None
    j=index+int(replace)
    after=modules[j].name if j<len(modules) else None
    if not before and name!='Input':return 'Start with Input'
    if before and not is_valid_connection(before,name):return f'{before} → {name}'
    if after and not is_valid_connection(name,after):return f'{name} → {after}'
    if MODULE_REGISTRY[name]['category']=='loss' and hasattr(window,'studio') and name!=window.studio.loss.currentText():
        return 'Choose the compatible task and loss first'
    if index:
        try:shape=get_output_shape(window,index-1)
        except (ValueError,IndexError):return ''
        if shape:
            if name.endswith('2d') and not shape.height:return 'Expected NCHW'
            if name in ('RNN','GRU','LSTM','MultiheadAttention','TransformerEncoderLayer','Conv1d') and (shape.height or not shape.length):
                return 'Expected NCL'
            if name=='Linear' and (shape.height or (shape.length or 1)>1):return 'Add Flatten before Linear'
    return ''


def update_module_item_states(window):
    tree=window.module_tree
    items=[x for x in window.model_canvas_scene.selectedItems() if hasattr(x,'module')]
    index=items[0].index+1 if items else len(window.workflow.modules)
    for row in range(tree.topLevelItemCount()):
        group=tree.topLevelItem(row)
        for col in range(group.childCount()):
            item=group.child(col)
            msg=reason(window,item.text(0),index)
            item.setDisabled(bool(msg))
            item.setToolTip(0,msg or f'Insert at {index+1}')