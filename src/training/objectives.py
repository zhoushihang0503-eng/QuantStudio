"""Loss, decoding and metrics for structured targets."""
import numpy as np
import torch
from torch import nn
from core.tasks import TASKS,CE,BCE

DENSE=('sequence_labeling','segmentation')
FLAGS=('binary','multilabel')


class Objective(nn.Module):
    def __init__(self,plan,bundle):
        super().__init__()
        task=self.task=plan['task']
        loss=plan['loss']
        if loss not in TASKS[task][2]:raise ValueError('Incompatible loss')
        self.loss=getattr(nn,loss)()
        self.explicit=plan.get('output_spec',{}).get('domain')=='probabilities'
        bundle.meta.output_domain='probabilities' if self.explicit else 'logits' if task in FLAGS+DENSE else 'values'
        y=bundle.train_y
        self.shape=list(y.shape[1:])
        if task=='binary':
            if self.shape not in ([],[1]):raise ValueError('Expected one binary label')
            self.shape=[1]
        if task in FLAGS and not np.isin(y,[0,1]).all():raise ValueError('Expected 0/1 targets')
        if task in ('multilabel','multioutput_regression') and (y.ndim!=2 or y.shape[1]<2):
            raise ValueError('Select multiple outputs')
        if task=='forecasting' and y.ndim!=3:raise ValueError('Expected targets N × P × D')
        if task in DENSE:
            if y.ndim!=(2 if task=='sequence_labeling' else 3) or np.any(y!=y.astype(int)) or y.min()<0:
                raise ValueError('Expected a dense map of non-negative class IDs')
        bundle.meta.target_shape=self.shape

    def forward(self,p,y):
        if self.explicit:
            p=getattr(p,'_qs_input',None)
            if p is None:raise ValueError('Missing pre-activation tensor for Output')
        if self.task in DENSE:
            if y.shape[1:]!=p.shape[2:] or (y!=y.long()).any() or y.min()<0 or y.max()>=p.size(1):
                raise ValueError('Invalid spatial axes or class IDs')
            return self.loss(p,y.long())
        if self.task=='forecasting':p=p.reshape(len(y),*self.shape)
        if self.task=='binary':y=y.reshape(-1,1)
        if self.task in FLAGS and not ((y==0)|(y==1)).all():raise ValueError('Expected 0/1')
        if p.shape!=y.shape:raise ValueError(f'Output {tuple(p.shape)} vs target {tuple(y.shape)}')
        return self.loss(p,y)


def decode(task,z,meta,x):
    if task in DENSE:return z.argmax(axis=1)
    if task in FLAGS:return (z>=(0.5 if meta.get('output_domain')=='probabilities' else 0)).astype(int)
    if task=='forecasting':return z.reshape(len(x),*meta['target_shape'])
    if task=='anomaly_detection':
        error=((z-x)**2).reshape(len(x),-1).mean(1)
        return np.stack([error,error>meta['threshold']],axis=1)
    return z


def metrics(task,p,y):
    if task=='anomaly_detection':return dict(flag_rate=float(p[:,1].mean()),mean_error=float(p[:,0].mean()))
    y=np.asarray(y).reshape(p.shape)
    if task in FLAGS:
        tp=((p==1)&(y==1)).sum()
        pr=tp/max(1,p.sum())
        rc=tp/max(1,y.sum())
        return dict(precision=float(pr),recall=float(rc),f1=float(2*pr*rc/max(pr+rc,1e-12)),hamming=float((p!=y).mean()))
    if task in DENSE:
        scores=[((p==k)&(y==k)).sum()/((p==k)|(y==k)).sum() for k in np.union1d(p,y)]
        return dict(acc=float((p==y).mean()),miou=float(np.mean(scores)))
    return dict(mae=float(np.abs(p-y).mean()),rmse=float(np.sqrt(((p-y)**2).mean())))


def evaluate(ctx):
    from training import artifacts
    task=ctx.task_type
    b=ctx.bundle
    meta=b.meta.__dict__
    ctx.model.eval()
    @torch.no_grad()
    def raw(x):
        a=torch.as_tensor(x,dtype=torch.float32)
        return torch.cat([ctx.model(batch) for batch in a.split(ctx.batch_size)]).numpy()
    if task=='anomaly_detection':
        if b.val_X is None:raise ValueError('Reserve normal validation data for calibration')
        err=(raw(b.val_X)-b.val_X)**2
        meta['threshold']=float(np.quantile(err.reshape(len(err),-1).mean(1),.95))
    artifacts.save_data_meta(ctx.run_dir,meta)
    x=b.test_X
    if x is None:return
    outputs=raw(x)
    p=decode(task,outputs,meta,x)
    maps={}
    if task in FLAGS+DENSE:
        from training.steps.class_saliency import class_saliency
        from training.steps.make_loader import make_loader
        loader=make_loader(x,b.test_y,ctx.loss_fn,ctx.batch_size,shuffle=False)
        classes=2 if task=='binary' else outputs.shape[1]
        sal=class_saliency(ctx.model,loader,classes,task=task,
                           explicit=ctx.loss_fn.explicit,info=maps)
        if sal is not None:
            maps["saliency"]=np.asarray(sal,dtype=np.float32)
    ctx.test_result=metrics(task,p,b.test_y)
    if task in ('forecasting','multioutput_regression'):
        from training.data.series import restore,errors
        spec=meta.get('series')
        ctx.test_result['per_output']=errors(restore(b.test_y,spec),restore(p,spec))
        np.savez_compressed(ctx.run_dir/'diagnostics.npz',task=task,target=b.test_y,prediction=p,
                            origins=np.asarray(getattr(b,'origins',{}).get('test',[])))
    else:
        np.savez_compressed(ctx.run_dir/'diagnostics.npz',task=task,x=x[:64],target=b.test_y[:64],prediction=p[:64],**maps)