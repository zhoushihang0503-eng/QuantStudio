import numpy as np
import torch
from core.model_builder import build_model,_sample_input
from core.training_plan import workflow_from_dict
from core.shape_inference.propagation import propagate_workflow
from training.data.base import load_bundle
from training.objectives import Objective
from training.steps.make_loader import make_loader


def validate(plan):
    data=load_bundle(plan['data_source'])
    workflow=workflow_from_dict(plan['workflow'])
    shape=list(_sample_input(propagate_workflow(workflow)[0].output_shape).shape[1:])
    if list(data.train_X.shape[1:])!=shape:
        raise ValueError(f'Input expects {shape}. Samples have {list(data.train_X.shape[1:])}. Review channel and flatten settings.')
    task=plan['task']
    net,loss=build_model(workflow)
    if task not in ('multiclass','regression'):loss=Objective(plan,data)
    if task=='anomaly_detection' and data.val_X is None:raise ValueError('Validation data required for calibration')
    if not any(p.requires_grad for p in net.parameters()):raise ValueError('Add a trainable layer')
    net.eval()
    with torch.no_grad():
        for fold in ('train','val','test'):
            X,y=getattr(data,fold+'_X'),getattr(data,fold+'_y')
            if X is None:continue
            if len(X)==0:raise ValueError('Empty '+fold+' split')
            if task=='multiclass' and (y.ndim!=1 or np.any(y!=y.astype(int)) or y.min()<0):
                raise ValueError('Class labels must be non-negative integer IDs')
            batch,target=next(iter(make_loader(X[:2],y[:2],loss,2,False)))
            pred=net(batch)
            if task=='multiclass':
                if pred.ndim!=2:
                    raise ValueError(f'Model Design · Expected [N,K], got {tuple(pred.shape)}')
                builtin=plan['data_source']['source']=='builtin'
                k=10 if builtin else int(data.train_y.max())+1
                if y.max()>=pred.shape[1] or (builtin and pred.shape[1]!=k):
                    raise ValueError(f'Model Design · Output width {pred.shape[1]} · class IDs {int(y.min())}…{int(y.max())} · need {max(k,int(y.max())+1)} outputs. Check Linear.out_features and label mapping.')
            if task=='regression' and (pred.shape!=(len(batch),1) or target.numel()!=len(batch)):
                raise ValueError('Scalar regression needs one prediction per sample')
            value=loss(pred,target)
            if value.ndim or not torch.isfinite(value):raise ValueError('Loss must be a finite scalar')
    return data.meta.fingerprint