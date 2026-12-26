import random
import numpy as np
import torch
from training.steps.atomic_torch_save import atomic_torch_save


def save_last_checkpoint(ctx,epoch):
    rng=np.random.get_state()
    state=dict(output_spec=ctx.plan.get("output_spec"),version=2,epoch=int(epoch),model_state_dict=ctx.model.state_dict(),
        optimizer_state_dict=ctx.optimizer.state_dict(),
        scheduler=ctx.scheduler.state_dict() if ctx.scheduler else None,
        rng=torch.get_rng_state(),python_rng=random.getstate(),
        numpy_rng=(rng[0],rng[1].tolist(),*rng[2:]),
        best=ctx.best_state,best_epoch=ctx.best_epoch,best_val=ctx.best_val,
        patience_count=ctx.epochs_since_best,base_lr=ctx.training['learning_rate'],
        sampler='epoch_boundary_global_torch_rng',amp=None,
        global_step=ctx.epoch_records[-1].get('global_step',epoch*len(ctx.train_loader)),fingerprint=ctx.bundle.meta.fingerprint)
    atomic_torch_save(state,ctx.run_dir/'model_last.pt')


def restore(ctx):
    import pathlib
    path=pathlib.Path(ctx.resume['run_dir'])/(ctx.resume.get('checkpoint') or 'model_last.pt')
    if not ctx.resume.get('load_optimizer',True) or path.name!='model_last.pt':return
    s=torch.load(path,map_location='cpu',weights_only=True)
    if s.get('version')!=2:return
    if s['fingerprint']!=ctx.bundle.meta.fingerprint:raise ValueError('Dataset mismatch')
    if s['base_lr']==ctx.training['learning_rate']:
        ctx.optimizer.load_state_dict(s['optimizer_state_dict'])
        if ctx.scheduler and s['scheduler']:ctx.scheduler.load_state_dict(s['scheduler'])
    ctx.best_state=s['best']
    ctx.best_epoch=s['best_epoch']
    ctx.best_val=s['best_val']
    ctx.epochs_since_best=s['patience_count']
    if ctx.best_state:atomic_torch_save(ctx.best_state,ctx.run_dir/'model_best.pt')
    random.setstate(s['python_rng'])
    rng=s['numpy_rng']
    np.random.set_state((rng[0],np.array(rng[1],dtype=np.uint32),*rng[2:]))
    torch.set_rng_state(s['rng'])