"""Shared inspection, role inference and split assembly for numeric NPZ archives."""
import hashlib
import math
import re
import zipfile

import numpy as np


def inspect_npz(path):
    result={}
    with zipfile.ZipFile(path) as z:
        if sum(m.file_size for m in z.infolist())>2**31:
            raise ValueError('Archive exceeds 2 GiB. Split it into smaller files.')
        for m in z.infolist():
            if not m.filename.endswith('.npy'):continue
            key=m.filename[:-4]
            with z.open(m) as f:
                version=np.lib.format.read_magic(f)
                reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
                shape,_,dtype=reader(f)
                if key in result or dtype.hasobject or not shape or min(shape)<=0 or math.prod(shape)*dtype.itemsize!=m.file_size-f.tell():
                    raise ValueError('Invalid array header or unsafe object array')
                result[key]=(shape,str(dtype))
    if not result:raise ValueError('No numeric arrays found')
    return result


def role(key):
    k=key.casefold()
    split=''
    for alias in ('train','test','val','valid','validation'):
        if k.startswith(alias+'_') or k.endswith('_'+alias):
            split='val' if alias.startswith('val') else alias
            k=k[len(alias)+1:] if k.startswith(alias+'_') else k[:-len(alias)-1]
            break
    return split,('X' if k in ('x','data','inputs','images','arr_0') else 'y' if k in ('y','labels','targets','arr_1') else '')


def resolve_pairs(headers,x=None,y=None,predict=False):
    candidates={}
    for key in headers:
        fold,kind=role(key)
        if kind:candidates.setdefault(fold,{}).setdefault(kind,[]).append(key)
    chosen={}
    for key,kind in ((x,'X'),(y,'y')):
        if not key:continue
        if key not in headers:raise ValueError(f'Unknown {kind} key. Review Sample Input.')
        split,detected=role(key)
        if detected and detected!=kind:raise ValueError('Input and target roles conflict')
        chosen[kind]=split
        candidates.setdefault(split,{})[kind]=[key]
    # A custom key without a split suffix can accompany an explicit train key.
    if set(chosen.values())=={'','train'}:
        for kind,fold in list(chosen.items()):
            if not fold:
                candidates['train'][kind]=candidates[''][kind]
                chosen[kind]='train'
    if len(set(chosen.values()))>1:raise ValueError('Input and label belong to different splits')
    if not predict and set(chosen.values())=={'train'}:
        # Match only exact siblings of the selected training names. Avoid
        # attaching unrelated arrays just because their shapes happen to fit.
        for key,kind in ((x,'X'),(y,'y')):
            if not key or role(key)!=('train',''):continue
            prefix=key.casefold().startswith('train_')
            stem=key[6:] if prefix else key[:-6]
            for other in headers:
                fold,_=role(other)
                if fold not in ('val','test'):continue
                parts=other.split('_',1) if prefix else other.rsplit('_',1)
                if len(parts)!=2:continue
                tag,base=parts if prefix else reversed(parts)
                if base==stem and tag.casefold() in ('test','val','valid','validation'):
                    candidates.setdefault(fold,{}).setdefault(kind,[]).append(other)
    if chosen:
        use=next(iter(chosen.values()))
        if predict or not use:candidates={use:candidates[use]}
        elif use!='train':raise ValueError('Training requires the train split')
        else:candidates.pop('',None)
    if predict and len(candidates)>1:raise ValueError('Choose an input key for prediction')
    if not candidates or ('' in candidates and len(candidates)>1):
        raise ValueError('Select the input and target keys in Sample Input')
    if not predict and '' not in candidates and 'train' not in candidates:
        raise ValueError('No training split. Test data can only be used for prediction.')
    pairs={}
    for fold,keys in candidates.items():
        a,b=keys.get('X',[]),keys.get('y',[])
        if len(a)!=1 or len(b)>1 or (not predict and not b):
            raise ValueError(f'{fold or "Dataset"} needs an unambiguous input and label pair')
        if b and (a[0]==b[0] or headers[a[0]][0][0]!=headers[b[0]][0][0]):
            raise ValueError(f'{fold or "Dataset"}: sample counts differ or keys overlap')
        pairs[fold]=(a[0],b[0] if b else None)
    return pairs


def preserved(p):
    from training.data.base import DataBundle,DatasetMeta
    from training.data.numpy_adapter import transform
    from training.data.vision import builtin_splits, resolved_names
    names=None
    if p['source']=='builtin':
        raw,names=builtin_splits(p['dataset'])
        p=dict(p,normalize='divide_255',add_channel_dim=p['input_format']=='image')
    else:
        path=p['x_paths'][0]
        headers=inspect_npz(path)
        pairs=resolve_pairs(headers,p.get('x_key'),p.get('y_key'))
        if 'qs_series' in headers and pairs!={k:('x_'+k,'y_'+k) for k in ('train','val','test')}:
            raise ValueError('Select x_train and y_train for a time-window file.')
        if '' in pairs:return None
        with np.load(path,allow_pickle=False) as z:
            raw={s:(z[x],z[y]) for s,(x,y) in pairs.items()}
            if 'class_names' in z and z['class_names'].ndim==1 and z['class_names'].dtype.kind=='U':
                names=z['class_names'].tolist()
    shape=tuple(a.shape[1:] for a in raw['train'])
    if any(tuple(a.shape[1:] for a in pair)!=shape for pair in raw.values()):
        raise ValueError('Array axes differ between splits')
    digest=hashlib.sha256()
    for key in sorted(raw):
        digest.update(key.encode())
        for arr in raw[key]:
            digest.update(str((arr.dtype,arr.shape)).encode())
            digest.update(np.ascontiguousarray(arr).data)
    seed=int(p.get('seed',42))
    rng=np.random.default_rng(seed)
    ids={k:np.arange(len(v[0])) for k,v in raw.items()}
    limit=p.get('max_samples',0)
    if limit and limit<len(ids['train']):
        ids['train']=(ids['train'] if p.get('split_mode')=='temporal' else rng.permutation(ids['train']))[:limit]
    derived='val' not in raw
    ratio=p.get('validation_ratio',.1)
    if derived and ratio:
        pool=ids['train']
        n=round(len(pool)*ratio)
        if not 0<n<len(pool):raise ValueError('Increase training samples or adjust validation percentage')
        if p.get('split_mode')!='temporal' and p.get('stratify') and raw['train'][1].ndim==1:
            labels=raw['train'][1][pool]
            order=[]
            for v in np.unique(labels):
                group=rng.permutation(pool[labels==v])
                order.extend(((i+.5)/len(group),a) for i,a in enumerate(group))
            pool=np.array([i for _,i in sorted(order)])
        elif p.get('split_mode')=='temporal':pool=pool[::-1]
        else:pool=rng.permutation(pool)
        ids['val'],ids['train']=pool[:n],pool[n:]
        if p.get('split_mode')=='temporal':
            gap=int(p.get('temporal_gap',0))
            if gap<0 or gap>=len(ids['train']):raise ValueError('Temporal gap leaves no training windows.')
            ids['train']=ids['train'][gap:]
            ids['train'].sort()
            ids['val'].sort()
        raw['val']=raw['train']
    values=[]
    indices=[]
    for fold in ('train','val','test'):
        if fold not in raw:
            values.extend([None,None])
            indices.append([])
            continue
        idx=ids[fold]
        indices.append(idx.tolist())
        x,y=(a[idx] for a in raw[fold])
        x,y,meta=transform(x,y,p)
        if p['source']=='builtin' and p['input_format']=='feature_vector':
            x=x.reshape(len(x),-1)
            meta.normalization['flatten']=True
            from training.data.vision import DATASETS
            meta.normalization['image_shape']=list(DATASETS[p['dataset']][0])
        if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Non-finite samples')
        if p.get('task') in ('reconstruction','anomaly_detection'):y=x.copy()
        values.extend([x,y])
    meta.source=p['source']
    meta.x_shape=list(values[0].shape[1:])
    meta.split=dict(mode='derived' if derived and ratio else 'provided',counts=list(map(len,indices)),
                    indices=indices,validation_source='train' if derived else 'val')
    meta.seed=seed
    meta.fingerprint=digest.hexdigest()
    if p.get('task','multiclass')=='multiclass':
        labels=raw['train'][1]
        if labels.ndim>1:labels=values[1]
        meta.num_classes=int(labels.max())+1
        if not 1<=meta.num_classes<=100000:raise ValueError('Invalid class range')
        names=resolved_names(names,meta.fingerprint)
        meta.class_names=names if names and len(names)==meta.num_classes else list(map(str,range(meta.num_classes)))
    else:meta.num_classes,meta.class_names=0,[]
    bundle=DataBundle(*values,meta)
    if p['source']=='numpy' and 'qs_series' in headers:
        from training.data.series import prepare
        prepare(bundle,p,path)
    return bundle