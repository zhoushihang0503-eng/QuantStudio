"""Forward windows and train-only transforms. No paths in run metadata."""
import numpy as np
import hashlib

FOLDS = ('train','val','test')
TASKS = ('forecasting','multioutput_regression')


def windows(dates, features, target, length, horizons, split, finance=False, gap=0):
    dates=np.asarray(dates,dtype='datetime64[D]')
    x=np.asarray(features,dtype=float)
    y=np.asarray(target,dtype=float)
    h=np.array(sorted(set(horizons)),dtype=int)
    if x.ndim!=2 or len(x)!=len(dates) or y.shape!=(len(x),) or not x.shape[1]:
        raise ValueError('Expected one row per date and at least one feature.')
    if np.isnat(dates).any() or np.any(dates[1:]<=dates[:-1]):
        raise ValueError('Dates must be unique and increasing.')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Missing or non-finite numeric values.')
    if length<1 or gap<0 or not len(h) or h[0]<1 or (finance and np.any(y<=0)):
        raise ValueError('Check window, horizons and positive prices.')
    if len(split)!=3 or min(split)<=0 or sum(split)!=100:
        raise ValueError('Use three positive split percentages adding to 100.')
    i,j=(np.cumsum(split)[:2]*len(y)//100).tolist()
    t=np.arange(length-1,len(y)-int(h[-1]))
    if (len(t)*length*x.shape[1]+len(t)*len(h)*2)*4>512*1024**2:
        raise ValueError('Reduce window size or row count (512 MiB limit).')
    if finance:
        squared=np.r_[0.,np.cumsum(np.diff(np.log(y))**2)]
        values=np.stack([a for k in h for a in ((y[t+k]/y[t]-1)*100,
                        np.sqrt(np.maximum(0,squared[t+k]-squared[t]))*100)],axis=1)
    else:
        values=y[t[:,None]+h][:,:,None]
    data={'qs_series':np.array([1,int(finance),length,gap,*h],dtype=np.int64)}
    view=np.lib.stride_tricks.sliding_window_view(x,length,axis=0) if len(t) else None
    for fold,start,end in zip(FOLDS,[0,i,j],[i,j,len(y)]):
        take=(t>=start)&(t+h[-1]<end-(gap if fold!='test' else 0))
        if take.sum()<2:raise ValueError('Too few windows after removing cross-boundary targets.')
        data['x_'+fold]=view[t[take]-length+1].astype('f')
        data['y_'+fold]=values[take].astype('f')
        data['origin_'+fold]=dates[t[take]].astype('int64')
    data['latest_window']=x[-length:].T[None].astype('f')
    return data


def prepare(bundle,source,path):
    with np.load(path,allow_pickle=False) as z:
        cfg=z['qs_series'].tolist()
        version,finance,length,gap,*steps=cfg
        if finance not in (0,1) or len(steps)>10000 or any(type(v)!=int for v in cfg):
            raise ValueError('Invalid window metadata.')
        task=TASKS[finance]
        if version!=1 or source.get('task')!=task or not steps:
            raise ValueError('Window file requires '+task)
        if source.get('normalize') in (True,'divide_255') or source.get('add_channel_dim') or source.get('label_transform','none')!='none':
            raise ValueError('Window file: disable Divide by 255, Add Channel and label transforms.')
        if source.get('max_samples') or bundle.meta.split['mode']!='provided':
            raise ValueError('Use all three original folds and unlimited samples for window files.')
        labels=([label for h in steps for label in (f'Return +{h} (%)',f'Vol +{h} (%)')]
                if finance else [f't+{h}' for h in steps])
        digest=hashlib.sha256(bundle.meta.fingerprint.encode())
        digest.update(z['qs_series'].tobytes())
        origins={}
        for fold in FOLDS:
            days=z['origin_'+fold]
            if days.shape!=(len(getattr(bundle,fold+'_X')),) or not np.issubdtype(days.dtype,np.integer):
                raise ValueError('Invalid origin dates')
            digest.update(days.tobytes())
            origins[fold]=days.astype('datetime64[D]').astype(str).tolist()
    x,y=bundle.train_X,bundle.train_y
    if x.ndim!=3 or x.shape[-1]!=length or int(np.prod(y.shape[1:]))!=len(labels):
        raise ValueError('Invalid window shape')
    xm=x.mean((0,2),dtype=np.float64).astype('f')
    xs=x.std((0,2),dtype=np.float64).astype('f')
    ym=y.mean(0,dtype=np.float64)
    ys=y.std(0,dtype=np.float64)
    xs[xs==0]=1
    ys[ys==0]=1
    for fold in FOLDS:
        X=getattr(bundle,fold+'_X')
        Y=getattr(bundle,fold+'_y')
        setattr(bundle,fold+'_X',(X-xm[:,None])/xs[:,None])
        setattr(bundle,fold+'_y',((Y-ym)/ys).astype('f'))
    bundle.meta.normalization.update(mean=xm.tolist(),std=xs.tolist())
    bundle.meta.series=dict(labels=labels,mean=ym.tolist(),std=ys.tolist(),length=length,
                            gap=gap,horizons=steps,finance=bool(finance))
    bundle.meta.fingerprint=digest.hexdigest()
    bundle.origins=origins


def restore(array,spec):
    if not spec:return np.asarray(array)
    return np.asarray(array)*np.asarray(spec['std'])+np.asarray(spec['mean'])


def columns(shape,spec=None):
    if spec:return spec['labels']
    if len(shape)==2:
        return [f't+{i+1} / Y{j+1}' for i in range(shape[0]) for j in range(shape[1])]
    return [f'Y{i+1}' for i in range(int(np.prod(shape)))]


def errors(y,p):
    y=np.asarray(y,dtype=float).reshape(len(y),-1)
    p=np.asarray(p,dtype=float).reshape(len(p),-1)
    residual=p-y
    mse=np.mean(residual**2,axis=0)
    var=y.var(0)
    return [dict(mae=float(a),rmse=float(np.sqrt(m)),r2=float(1-m/v) if v>0 else None)
            for a,m,v in zip(abs(residual).mean(0),mse,var)]