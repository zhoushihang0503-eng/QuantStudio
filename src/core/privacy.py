"""Per-user file bindings are separate from portable experiment metadata."""
import json,re,uuid,os
from collections import OrderedDict
from threading import RLock

# Bindings for the current process only. Never serialized into a portable run.
_session=OrderedDict()
_lock=RLock()


def session_bind(key,values):
    if not re.fullmatch('[a-f0-9]{32}',key or ''):return
    with _lock:
        _session[key]=deepcopy({k:values[k] for k in KEYS if k in values})
        _session.move_to_end(key)
        while len(_session)>64:_session.popitem(last=False)


def session_source(source):
    with _lock:
        return dict(source,**deepcopy(_session.get(source.get('binding_id'),{})))

from copy import deepcopy
from pathlib import Path
from core.paths import _user_data_dir

KEYS=('recipe','file_paths','x_paths','y_paths','input_columns','label_column','x_key','y_key')

def sanitize(text):
    return re.sub(r'(?i)(?:[a-z]:[\\/]|\\\\|/(?:home|users|tmp)/)[^\n"]*','[local]',str(text))

def snapshot(plan):
    data=deepcopy(plan)
    data['training'].pop('output_dir',None)
    resume=data.get('resume',{})
    if resume.get('run_dir'):resume['run_dir']=Path(resume['run_dir']).name
    source=data['data_source']
    for k in KEYS: data.get('input_definition',{}).pop(k,None)
    if source.get('source') in ('builtin','demo'):return data
    values={k:source.pop(k) for k in KEYS if k in source}
    for k in KEYS:data.get('input_definition',{}).pop(k,None)
    key=uuid.uuid4().hex
    source['binding_id']=key
    if source.get('remember'):
        folder=_user_data_dir()/'bindings'
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/(key+'.json')
        path.write_text(json.dumps(values),'utf8')
    return data

def resolve(plan):
    source=plan['data_source']
    key=source.get('binding_id','')
    if re.fullmatch('[a-f0-9]{32}',key):
        p=_user_data_dir()/'bindings'/(key+'.json')
        if p.is_file():source.update(json.loads(p.read_text('utf8')))
    return plan