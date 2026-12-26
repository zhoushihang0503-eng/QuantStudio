from pathlib import Path
import numpy as np


def frame(params):
    import pandas as pd
    tables=[]
    for f in params.get('file_paths',[]):
        df=pd.read_parquet(f) if params['source']=='parquet' else pd.read_csv(f,sep='\t' if Path(f).suffix.lower()=='.tsv' else ',')
        if tables and list(df.columns)!=list(tables[0].columns):
            raise ValueError('Column names or order changed')
        tables.append(df)
    if not tables:raise ValueError('Select data files first')
    return pd.concat(tables,ignore_index=True)


def table_data(p):
    from training.data.base import DatasetMeta
    df=frame(p)
    ys=[v.strip() for v in (p.get('label_column') or str(df.columns[-1])).split(',')]
    xs=p.get('input_columns') or [v for v in df.columns if v not in ys]
    if set(xs)&set(ys) or len(set(xs))!=len(xs):raise ValueError('Duplicate or leaked target')
    x=df[xs].to_numpy(dtype='float32')
    y=df[ys].to_numpy()
    meta=DatasetMeta(source=p['source'],x_shape=list(x.shape[1:]),dtype='float32')
    meta.feature_names=list(xs)
    meta.target_names=ys
    if y.shape[1]==1:y=y[:,0]
    if p.get('task')=='multiclass':
        if df[ys].isnull().values.any():raise ValueError('Missing labels')
        labels,y=np.unique(y,return_inverse=True)
        meta.class_names=list(map(str,labels))
        meta.num_classes=len(labels)
    return x,y.astype('float32'),meta


def demo(p):
    from training.data.base import DatasetMeta
    rng=np.random.default_rng(42)
    n=600
    t=p['task']
    k=p.get('outputs',3)
    shape=p.get('shape') or [8]
    x=rng.normal(size=(n,*shape)).astype('float32')
    v=x.reshape(n,-1)
    if t=='multiclass':
        y=(v @ rng.normal(size=(v.shape[1],k))).argmax(1)
    elif t=='binary':y=(v[:,0]>0).astype('float32')
    elif t=='regression':y=v[:,0]*2-v[:,1]
    elif t=='multilabel':y=(v @ rng.normal(size=(v.shape[1],k))>0).astype('float32')
    elif t=='multioutput_regression':y=v @ rng.normal(size=(v.shape[1],k))
    elif t=='forecasting':
        a=np.arange(n)[:,None]*.17+np.arange(shape[-1])[None,:]*.2
        x=np.sin(a)[:,None,:].astype('float32')
        y=np.sin(a[:,-1:]+.2*np.arange(1,k+1))[:,:,None]
    elif t in ('segmentation','sequence_labeling'):y=(x[:,0]>0).astype('int64')
    elif t=='denoising':
        y=x.copy()
        x+=rng.normal(0,.15,x.shape)
    else:y=x.copy()
    meta=DatasetMeta(source='demo',x_shape=list(x.shape[1:]),dtype='float32')
    if t=='multiclass':
        meta.num_classes=k
        meta.class_names=list(map(str,range(k)))
    return x,y,meta