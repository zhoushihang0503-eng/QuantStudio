"""One public tensor boundary for model creation, runtime and export."""
import hashlib
import json
from torch import nn


class ProbabilitySigmoid(nn.Sigmoid):
    def forward(self, x):
        out=super().forward(x)
        out._qs_input=x
        return out


def describe(plan):
    task=plan['task']
    nodes=plan['workflow']['modules']
    indexes=[i for i,n in enumerate(nodes) if n['name']=='Output']
    if len(indexes)!=1 or indexes[0]<1:
        raise ValueError('Model Design · Add one Output after the prediction head.')
    i=indexes[0]
    if [m['name'] for m in nodes[i+1:]] != ([plan['loss']] if task in ('multiclass','regression') else []):
        raise ValueError('Model Design · Only the training loss may follow Output.')
    prev=nodes[i-1]
    name=prev['name']
    multi=task in ('multiclass','segmentation','sequence_labeling')
    flags=task in ('binary','multilabel')
    act=name if name in ('Softmax','Sigmoid') else None
    if multi and act=='Sigmoid' or flags and act=='Softmax':
        raise ValueError(f'Model Design · {name} is incompatible with {task}.')
    if multi and act=='Softmax':
        rank={'multiclass':2,'sequence_labeling':3,'segmentation':4}[task]
        if prev['params'].get('dim',0) not in (0,1-rank):
            raise ValueError('Model Design · Softmax must use the class axis (canvas dim=0).')
    if act and i>=2 and nodes[i-2]['name'] in ('Softmax','Sigmoid'):
        raise ValueError('Model Design · Duplicate output activation.')
    domain=('probabilities' if act else 'logits') if multi or flags else 'values'
    graph=json.dumps(nodes[:i+1],sort_keys=True,ensure_ascii=False).encode()
    return dict(version=1,node=i+1,task=task,activation=act,domain=domain,
                class_axis=1 if multi else None,threshold=0.5 if flags else None,
                forward_hash=hashlib.sha256(graph).hexdigest())
