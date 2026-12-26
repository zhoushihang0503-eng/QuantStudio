from core.privacy import sanitize
import re

MESSAGES={
 'cancel':('Adding {} was cancelled.','已取消添加 {}。'),
 'selected':('{}  ·  {} layers','{}  ·  {} 个模块'),
 'preparing':('Checking the model and samples…','正在检查模型与样本…'),
 'invalid':('Training has not started. Review Sample Input and Model Design. {}','训练尚未开始。请检查样本输入和模型设计。{}'),
 'failed':('Training failed. {}','训练失败。{}'),
 'stopped':('Training cancelled.','训练已取消。')
}


def show(w,key,*args):
    s=w.studio
    s.last_event=(key,args)
    message=MESSAGES[key][int(s.zh)].format(*args)
    if key=='selected' and not s.zh and args[1]==1:
        message=f'{args[0]}  ·  1 layer' 
    if key=='selected':w.property_name.setText(message)
    w.statusBar().showMessage(message)
    w.log_view.appendPlainText(message)
    if key in ('invalid','preparing','failed','stopped'):w.training_status_label.setText(message)


def clean(w,error):
    text=sanitize(error).splitlines()
    value=text[0][:240] if text else ''
    if not w.studio.zh and re.search('[一-鿿]',value):
        return 'Check file selection, dimensions, labels and training settings.'
    return value


def redraw(w):
    s=w.studio
    rows=w.log_view.toPlainText().splitlines()
    for i,line in enumerate(rows):
        for en,zh in MESSAGES.values():
            old,new=(en,zh) if s.zh else (zh,en)
            m=re.fullmatch(re.escape(old).replace(r'\{\}','(.*?)'),line)
            if m:
                rows[i]=new.format(*m.groups())
                break
    w.log_view.setPlainText('\n'.join(rows))
    if hasattr(s,'last_event'):
        key,args=s.last_event
        if key=='selected':w.property_name.setText(MESSAGES[key][int(s.zh)].format(*args))