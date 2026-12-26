"""Version 1 interval-event recipes with fully reviewed labels."""
from pathlib import Path
import hashlib,json
import numpy as np


def parse(file):
    path=Path(file).resolve()
    spec=json.loads(path.read_text('utf-8-sig'))
    if spec['recipe_version']!=1 or spec['join']['mode']!='interval_overlap' or spec['join']['bounds']!='[)':
        raise ValueError('Expected v1 interval_overlap [)')
    if spec['target']['coverage']!='fully_reviewed' or spec['target']['rule']!='coverage_gte':
        raise ValueError('Requires fully reviewed intervals')
    if spec['split']['method']!='explicit_group' or spec['inputs']['layout']!='NCL':
        raise ValueError('Expected explicit_group and NCL')
    if spec['window']['tail']!='drop' or spec['sample']['gap_policy']!='split':
        raise ValueError('Expected split on gaps and drop tails')
    if spec['transforms']!=[dict(op='standardize',axis='channel',fit_on='train_unique_raw_points')]:
        raise ValueError('Unsupported transforms')
    for s in spec['sources']:
        f=(path.parent/s['path']).resolve()
        if not f.is_relative_to(path.parent) or f.suffix.lower()!='.csv' or s['time_unit']!='ms':
            raise ValueError('Use CSV files in the recipe directory, in ms')
    return spec


def load(p):
    import pandas as pd
    from training.data.base import DataBundle,DatasetMeta
    path=Path(p['recipe'])
    r=parse(path)
    sources={s['id']:s for s in r['sources']}
    read=lambda s:pd.read_csv(path.resolve().parent/s['path'])
    signals=read(sources[r['inputs']['source']])
    ann=sources[r['target']['source']]
    events=read(ann)
    start,end=ann['interval']
    keys=r['sample']['group_by']
    time=r['sample']['sort_by']
    step=r['sample']['period_ms']
    channels=r['inputs']['channels']
    classes=r['target']['classes']
    label=r['target']['field']
    size,stride=r['window']['length'],r['window']['stride']
    threshold=r['target']['threshold']
    if min(size,stride,step)<=0 or not 0<threshold<=1:raise ValueError('Check window or threshold')
    if keys!=r['join']['keys'] or r['split']['key'] not in keys:raise ValueError('Group key mismatch')
    if events.isna().any().any() or signals[keys+[time]+channels].isna().any().any():raise ValueError('Missing values')
    if (events[end]<=events[start]).any() or not set(events[label])<=set(classes):raise ValueError('Check event intervals and classes')
    folds=('train','val','test')
    assignment={}
    for i,fold in enumerate(folds):
        for v in r['split'][fold]:
            if v in assignment:raise ValueError('Overlapping groups')
            assignment[v]=i
    X=[[],[],[]]
    Y=[[],[],[]]
    used=set()
    coordinates=[]
    for group,g in signals.groupby(keys,sort=False):
        group=group if isinstance(group,tuple) else (group,)
        subset=events
        for key,val in zip(keys,group):subset=subset[subset[key]==val]
        idx=assignment[g[r['split']['key']].iloc[0]]
        g=g.sort_values(time)
        if g[time].duplicated().any():raise ValueError('Duplicate timestamps')
        for _,part in g.groupby(g[time].diff().ne(step).cumsum()):
            for j in range(0,len(part)-size+1,stride):
                w=part.iloc[j:j+size]
                if idx==0:used.update(w.index)
                X[idx].append(w[channels].to_numpy().T)
                a=float(w[time].iloc[0])
                b=a+size*step
                coordinates.append([idx,int(w.index[0]),a,b])
                flags=[]
                for cls in classes:
                    covered=0
                    last=a
                    for left,right in sorted(subset[subset[label]==cls][[start,end]].values.tolist()):
                        covered+=max(0,min(right,b)-max(left,last))
                        last=max(last,right)
                    flags.append(covered>=(b-a)*threshold)
                Y[idx].append(flags)
    if not all(X):raise ValueError('Each fold needs at least one full window')
    raw=signals.loc[sorted(used),channels].to_numpy(dtype=float)
    if not np.isfinite(raw).all():raise ValueError('Non-finite channel')
    mean=raw.mean(0)
    std=raw.std(0)
    std[std==0]=1
    arrays=[]
    fingerprint=hashlib.sha256(json.dumps(r,sort_keys=True).encode())
    for xs,ys in zip(X,Y):
        x=((np.asarray(xs)-mean[:,None])/std[:,None]).astype('float32')
        y=np.asarray(ys,dtype='float32')
        if not np.isfinite(x).all():raise ValueError('Non-finite signal')
        arrays.extend([x,y])
        fingerprint.update(x.tobytes()+y.tobytes())
    meta=DatasetMeta(source='events',x_shape=[len(channels),size],dtype='float32',
          split=dict(mode='explicit_group',counts=list(map(len,X)),coordinates=coordinates),
          normalization=dict(mean=mean.tolist(),std=std.tolist()))
    meta.fingerprint=fingerprint.hexdigest()
    meta.feature_names=channels
    meta.target_names=classes
    return DataBundle(*arrays,meta)